//! A CLI-owned daemon must also exit when its terminal client crashes.
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::ptr;

pub fn monitor(owner: libc::pid_t) -> io::Result<()> {
    let check_parent = || {
        // SAFETY: getppid has no arguments or caller obligations.
        if owner <= 1 || unsafe { libc::getppid() } != owner {
            return Err(io::Error::other("launching Alloy client has exited"));
        }
        Ok(())
    };
    check_parent()?;
    // SAFETY: kqueue returns a new descriptor on success.
    let fd = unsafe { libc::kqueue() };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the successful kqueue call transferred unique ownership.
    let queue = unsafe { OwnedFd::from_raw_fd(fd) };
    let change = libc::kevent {
        ident: owner as usize,
        filter: libc::EVFILT_PROC,
        flags: libc::EV_ADD | libc::EV_ONESHOT,
        fflags: libc::NOTE_EXIT,
        data: 0,
        udata: ptr::null_mut(),
    };
    // SAFETY: one initialized change, no output buffer or timeout.
    if unsafe { libc::kevent(fd, &change, 1, ptr::null_mut(), 0, ptr::null()) } < 0 {
        return Err(io::Error::last_os_error());
    }
    // Close the race between reading the parent and registering its exit.
    check_parent()?;
    std::thread::Builder::new()
        .name("alloy-owner".into())
        .spawn(move || {
            loop {
                let mut event = std::mem::MaybeUninit::uninit();
                // SAFETY: the queue stays owned here, with storage for one event.
                let count = unsafe {
                    libc::kevent(
                        queue.as_raw_fd(),
                        ptr::null(),
                        0,
                        event.as_mut_ptr(),
                        1,
                        ptr::null(),
                    )
                };
                if count < 0 && io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                // This queue has a single one-shot registration. Fail closed if
                // the kernel can no longer tell us whether our owner is alive.
                std::process::exit(if count == 1 { 0 } else { 1 });
            }
        })?;
    Ok(())
}
