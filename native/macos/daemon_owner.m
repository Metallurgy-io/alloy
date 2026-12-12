// The macOS host establishes ownership before calling the Rust daemon.
// A standalone daemon has no owner. Diagnostics never enter this path.
#import <Foundation/Foundation.h>
#include <errno.h>
#include <limits.h>
#include <sys/event.h>
#include <unistd.h>

static int watchOwner(void) {
    const char *text = getenv("ALLOY_CLI_OWNER_PID");
    if (!text) return 0;
    char *end = NULL;
    errno = 0;
    long owner = strtol(text, &end, 10);
    if (errno || end == text || *end || owner <= 1 || owner > INT_MAX) return EINVAL;
    if (owner != getppid()) return ESRCH;
    int queue = kqueue();
    if (queue < 0) return errno;
    struct kevent change;
    EV_SET(&change, (uintptr_t)owner, EVFILT_PROC, EV_ADD | EV_ONESHOT, NOTE_EXIT, 0, NULL);
    int error = 0;
    if (kevent(queue, &change, 1, NULL, 0, NULL) < 0) error = errno;
    else if (owner != getppid()) error = ESRCH;
    if (error) {
        close(queue);
        return error;
    }
    [NSThread detachNewThreadWithBlock:^{
        @autoreleasepool {
            [NSThread currentThread].name = @"alloy-owner";
            struct kevent event;
            int count;
            do {
                count = kevent(queue, NULL, 0, &event, 1, NULL);
            } while (count < 0 && errno == EINTR);
            close(queue);
            _exit(count == 1 && !(event.flags & EV_ERROR) ? EXIT_SUCCESS : EXIT_FAILURE);
        }
    }];
    return 0;
}

int alloy_macos_run(void (*rust_daemon)(void *), void *context) {
    @autoreleasepool {
        int error = watchOwner();
        if (!error) rust_daemon(context);
        return error;
    }
}
