// One private queue per retained checkpoint file. The Rust owner holds the
// watched descriptor open from before hashing until eviction.
#include <sys/event.h>
#include <fcntl.h>
#include <unistd.h>

extern "C" int alloy_watch_checkpoint(int fd) {
    int queue = kqueue();
    if (queue < 0) return -1;
    struct kevent change;
    EV_SET(&change, fd, EVFILT_VNODE, EV_ADD | EV_ONESHOT,
           NOTE_WRITE | NOTE_EXTEND | NOTE_DELETE | NOTE_RENAME |
           NOTE_ATTRIB | NOTE_LINK | NOTE_REVOKE, 0, nullptr);
    if (fcntl(queue, F_SETFD, FD_CLOEXEC) < 0 ||
        kevent(queue, &change, 1, nullptr, 0, nullptr) != 0) {
        close(queue);
        return -1;
    }
    return queue;
}

extern "C" bool alloy_checkpoint_unchanged(int queue) {
    struct kevent event;
    const struct timespec immediate = {0, 0};
    return kevent(queue, nullptr, 0, &event, 1, &immediate) == 0;
}
