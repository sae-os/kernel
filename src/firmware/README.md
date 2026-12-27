# Kernel firmware service

Drivers call `firmware::request("vendor/file.bin")` from boot or sleeping
task context. Names are relative, up to 255 ASCII bytes, with letters,
digits, dots, underscores and hyphens in each component. Empty, dot and
parent components are invalid. The returned handle owns immutable bytes.
Clones share the same allocation.

The static provider order checks the boot RAM filesystem under
`/lib/firmware` first. Only a missing path in task context allows
`/usr/lib/firmware` as a fallback. Keep both trees root-controlled and
stable. Components must be root-owned without group or other write access.
Symlinks are rejected. A file must be regular, nonempty and at most 2 MiB.
Drivers validate the file format. A provider must never call request
recursively because the sleep lock serializes loads.

The cache holds weak references to up to 64 live images with an 8 MiB
payload budget. A miss may temporarily allocate one additional file before
admission. Dropping the last strong handle releases the bytes. A pin guard
keeps an image alive until the guard is dropped. Each guard charges the
full file size against a 4 MiB pin budget, even for a shared image.

Use `request_async` from boot or task context for deferred completion.
The queue accepts up to 32 pending callbacks. Invalid names and full
queues return errors without scheduling callbacks. Once accepted, a
request delivers one result in worker context, including cache hits.
The callback must own the state it needs and must not wait for a second
callback on the same worker. Dropping the ticket lets work continue.
A successful cancel delivers Cancelled when the worker reaches that item.
A failed cancel means work already started or cancellation already won.
No queued callback can run before the scheduler starts.
