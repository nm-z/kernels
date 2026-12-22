package mux

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// die is one graphics die: its address on the bus, by which a lease names it, and the name its maker's runtime takes.
type die struct{ at, name string }

// dieEnv tells a service which dies its lease holds: DSH_GPUS has their addresses, and the variables of the runtimes
// hide the other dies from it. They keep the order of the runtime, so a service that has all dies counts them as ever.
func (c *cards) dieEnv(leased []string) map[string]string {
	env := map[string]string{}
	if len(leased) == 0 {
		return env
	}
	env["DSH_GPUS"] = strings.Join(leased, ",")
	held := map[string]bool{}
	for _, at := range leased {
		held[at] = true
	}
	for name, dies := range map[string][]die{"ROCR_VISIBLE_DEVICES": c.amd(), "CUDA_VISIBLE_DEVICES": c.nvidia()} {
		var seen []string
		for _, d := range dies {
			if held[d.at] {
				seen = append(seen, d.name)
			}
		}
		if len(seen) > 0 {
			env[name] = strings.Join(seen, ",")
		}
	}
	return env
}

// amd is the dies that AMD's driver can reckon on, in the order in which its runtime counts them.
func (c *cards) amd() []die {
	nodes, _ := os.ReadDir(c.kfd)
	sort.Slice(nodes, func(i, j int) bool { return number(nodes[i].Name()) < number(nodes[j].Name()) })
	var out []die
	for _, node := range nodes {
		b, err := os.ReadFile(filepath.Join(c.kfd, node.Name(), "properties"))
		if err != nil {
			continue
		}
		about := map[string]uint64{}
		for _, line := range strings.Split(string(b), "\n") {
			if name, value, ok := strings.Cut(line, " "); ok {
				about[name] = number(value)
			}
		}
		if about["simd_count"] == 0 { // a processor
			continue
		}
		where := about["location_id"] // bus, slot and function
		d := die{at: fmt.Sprintf("%04x:%02x:%02x.%d", about["domain"], where>>8&0xff, where>>3&0x1f, where&7), name: strconv.Itoa(len(out))}
		if id := about["unique_id"]; id != 0 {
			d.name = fmt.Sprintf("GPU-%016x", id)
		}
		out = append(out, d)
	}
	return out
}

func number(s string) uint64 {
	n, _ := strconv.ParseUint(strings.TrimSpace(s), 10, 64)
	return n
}

var nvidiaID = regexp.MustCompile(`(?m)^GPU UUID:\s*(\S+)`)

func (c *cards) nvidia() []die {
	found, _ := os.ReadDir(c.nv)
	var out []die
	for _, card := range found { // in the order of the bus
		b, _ := os.ReadFile(filepath.Join(c.nv, card.Name(), "information"))
		if id := nvidiaID.FindSubmatch(b); id != nil {
			out = append(out, die{at: card.Name(), name: string(id[1])})
		}
	}
	return out
}
