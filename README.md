# SaeOS kernel

The monolithic x86-64 kernel, host model and verification sources for [SaeOS](https://github.com/sae-os/distribution).

## Development

Follow the [distribution build guide](https://github.com/sae-os/distribution/blob/main/docs/build.md).
From an initialized distribution directory, use the four-project kernel profile:

```sh
mess sync --profile kernel
nix develop .#kernel
make defconfig
cd sources/kernel
make bios uefi
make check
```

Kernel Make targets also include `asm`, `clippy` and `clean`. Direct builds
write to `target/` here. Set `O` to change the output directory and
`PROFILE=dev-kernel` or `PROFILE=release` for optimized builds.
Set `CONFIG` to select a Ratconf file or `FEATURES` to pass a resolved list.
By default Make reads the distribution configuration if present. The
distribution Makefile passes its own features and output directory.

Run Cargo from this directory to load the firmware flags. The kernel and
three Kani packages share a lockfile. The ELF, ABI and crypto dependencies
are sibling checkouts under the distribution root.

Run `reuse lint` here. Send patches to saeos-devel@googlegroups.com as the
[development guide](https://github.com/sae-os/distribution/blob/main/docs/development.md)
describes, or open a pull request in this repository. For linked changes, test
the combined workspace and name the related series or pull requests.

The [MAINTAINERS](https://github.com/sae-os/distribution/blob/main/MAINTAINERS)
file of the distribution lists who looks after each part of the kernel.

## Licensing

See [AUTHORS](AUTHORS), [AGPL-3.0-only](LICENSE) and [file-level terms](REUSE.toml).
