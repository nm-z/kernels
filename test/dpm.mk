# The power check (codex/PROTOCOL.md) as a program, for the machines with the cards, where nothing is built.
TESTS += dpm
dpm:
	@mkdir -p $(PROGRAMS)
	cd codex && CGO_ENABLED=0 go build -buildvcs=true -o '$(abspath $(PROGRAMS))/dpm' ./cmd/dpm
