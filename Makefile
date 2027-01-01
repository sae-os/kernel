# The distribution can supply resolved FEATURES and a shared target directory.
.DEFAULT_GOAL := bios
O ?= target
PROFILE ?= dev
RATCONF ?= ratconf
CONFIG ?= $(wildcard ../../.config)

ifeq ($(origin FEATURES),undefined)
config-args = $(if $(CONFIG),--config "$(abspath $(CONFIG))")
define resolve-features
$(eval kernel-settings := $(shell $(RATCONF) --root . $(config-args) build-settings))\
$(if $(filter-out 0,$(.SHELLSTATUS)),$(error Cannot resolve kernel features))\
$(eval export SAEOS_LIMITS := $(firstword $(kernel-settings)))\
$(eval FEATURES := $(word 2,$(kernel-settings)))\
$(FEATURES)
endef
FEATURES = $(strip $(resolve-features))
endif

BIOS := x86_64-unknown-none
UEFI := x86_64-unknown-uefi
target = $(if $(filter %-uefi uefi,$@),$(UEFI),$(BIOS))
args = --locked -p saeos --target-dir "$(O)" --target $(target) \
       --profile $(PROFILE) $(if $(FEATURES),--features "$(FEATURES)")

.PHONY: bios uefi check check-bios check-uefi clippy clippy-bios clippy-uefi asm asm-bios asm-uefi clean
bios uefi:
	cargo build $(args)

check: check-bios check-uefi
check-bios check-uefi:
	cargo check $(args)

clippy: clippy-bios clippy-uefi
clippy-bios clippy-uefi:
	cargo clippy $(args) -- -D warnings

asm: asm-bios asm-uefi
asm-bios asm-uefi:
	cargo rustc $(args) -- --emit=asm

clean:
	cargo clean --target-dir "$(O)"
