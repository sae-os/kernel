//! Never invoke callbacks inline or under a queue lock. A ticket only cancels
//! pending work. Captures must own any device state needed until completion.
use super::{Error, Firmware, validate};
#[cfg(host_model)]
use crate::fs::lock::Mutex;
#[cfg(not(host_model))]
use crate::sync::IrqSpinMutex as Mutex;
use alloc::{boxed::Box, collections::VecDeque, string::String, sync::Arc};
use core::sync::atomic::{AtomicU8, Ordering};

const PENDING: u8 = 0;
const RUNNING: u8 = 1;
const CANCELLED: u8 = 2;
const LIMIT: usize = 32;
pub struct Ticket(Arc<AtomicU8>);
impl Ticket {
    /// A successful cancellation still completes on the worker with Cancelled.
    pub fn cancel(&self) -> bool {
        self.0
            .compare_exchange(PENDING, CANCELLED, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }
}
struct Work {
    name: String,
    state: Arc<AtomicU8>,
    done: Box<dyn FnOnce(Result<Firmware, Error>) + Send>,
}
impl Work {
    fn run(self, request: impl FnOnce(&str) -> Result<Firmware, Error>) {
        let result = if self
            .state
            .compare_exchange(PENDING, RUNNING, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            request(&self.name)
        } else {
            Err(Error::Cancelled)
        };
        (self.done)(result);
    }
}
static QUEUE: Mutex<VecDeque<Work>> = Mutex::new(VecDeque::new());

pub fn request_async(
    name: &str,
    done: impl FnOnce(Result<Firmware, Error>) + Send + 'static,
) -> Result<Ticket, Error> {
    validate(name)?;
    let state = Arc::new(AtomicU8::new(PENDING));
    let work = Work {
        name: name.into(),
        state: state.clone(),
        done: Box::new(done),
    };
    {
        let mut q = QUEUE.lock();
        if q.len() >= LIMIT {
            return Err(Error::QueueFull);
        }
        q.push_back(work);
    }
    #[cfg(not(host_model))]
    crate::scheduler::wake_one(&WAIT);
    Ok(Ticket(state))
}

#[cfg(not(host_model))]
static WAIT: crate::sync::IrqSpinMutex<crate::task::WaitQueue> = crate::sync::IrqSpinMutex::new(
    crate::task::WaitQueue::new(crate::scheduler::FIRMWARE_WAIT_ID),
);

#[cfg(not(host_model))]
pub(crate) fn start() {
    crate::scheduler::spawn_kernel_task(worker, "firmware");
}

#[cfg(not(host_model))]
fn worker() -> ! {
    loop {
        crate::scheduler::wait_event(&WAIT, || !QUEUE.lock().is_empty());
        let next = QUEUE.lock().pop_front();
        if let Some(work) = next {
            work.run(super::request);
        }
    }
}

#[cfg(test)]
#[test]
fn firmware_queue() {
    let ticket = request_async("a", |result| {
        assert!(matches!(result, Err(Error::Cancelled)));
        assert!(QUEUE.try_lock().is_some());
    })
    .unwrap();
    assert!(ticket.cancel());
    assert!(!ticket.cancel());
    for _ in 1..LIMIT {
        request_async("b", |r| assert!(matches!(r, Err(Error::Missing)))).unwrap();
    }
    assert!(matches!(
        request_async("c", |_| panic!()),
        Err(Error::QueueFull)
    ));
    let first = QUEUE.lock().pop_front().unwrap();
    first.run(|_| panic!());
    for _ in 1..LIMIT {
        let work = QUEUE.lock().pop_front().unwrap();
        work.run(|_| Err(Error::Missing));
    }
}
