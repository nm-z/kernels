package mux

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"sort"
	"syscall"
	"time"
)

// Weights that outlive the process that loaded them (PROTOCOL.md). A segment is a piece of memory behind a
// descriptor: a dma-buf of a card's memory, or a memfd. The memory exists as long as one descriptor or one mapping
// of it does, so mux keeps the weights of a service by keeping their descriptors, without a GPU library of its own.

// segment is one piece of a service's weights. mux understands none of its fields but the descriptor.
type segment struct {
	f     *os.File
	on    string // the memory it lies in, in the service's words (a card's PCI address)
	bytes int64
	sum   string // the service's checksum of the contents
}

// SegmentInfo is a segment as mux describes it to its service.
type SegmentInfo struct {
	Key   string `json:"key"`
	On    string `json:"on"`
	Bytes int64  `json:"bytes"`
	Sum   string `json:"sum"`
}

// WeightsInfo is what mux keeps for a service, as GET /v1/services shows it.
type WeightsInfo struct {
	Segments int   `json:"segments"`
	Bytes    int64 `json:"bytes"`
}

type weightsMsg struct {
	Op   string   `json:"op"`
	Keys []string `json:"keys"` // keep
	Key  string   `json:"key"`  // segment, put
	On   string   `json:"on"`   // put
	Sum  string   `json:"sum"`  // put
}

func (e *Service) weightsInfoLocked() *WeightsInfo {
	if len(e.weights) == 0 {
		return nil
	}
	in := &WeightsInfo{Segments: len(e.weights)}
	for _, g := range e.weights {
		in.Bytes += g.bytes
	}
	return in
}

// keepWeightsLocked closes every segment whose key is not in keys.
func (e *Service) keepWeightsLocked(keys []string) {
	want := make(map[string]bool, len(keys))
	for _, k := range keys {
		want[k] = true
	}
	n, bytes := 0, int64(0)
	for k, g := range e.weights {
		if !want[k] {
			g.f.Close()
			delete(e.weights, k)
			n, bytes = n+1, bytes+g.bytes
		}
	}
	if n > 0 {
		e.s.logf("service %s: let go of %d weight segments (%.2f GB)", e.name, n, float64(bytes)/1e9)
	}
}

func (e *Service) dropWeights() {
	e.mu.Lock()
	e.keepWeightsLocked(nil)
	e.mu.Unlock()
}

// serveWeights is the conversation of a service's process about its weights: one JSON line each way at a time, a
// descriptor beside the line that is about it.
func (e *Service) serveWeights(uc *net.UnixConn, p *proc) error {
	held := func() map[string]any {
		e.mu.Lock()
		defer e.mu.Unlock()
		segs := make([]SegmentInfo, 0, len(e.weights))
		for k, g := range e.weights {
			segs = append(segs, SegmentInfo{Key: k, On: g.on, Bytes: g.bytes, Sum: g.sum})
		}
		sort.Slice(segs, func(i, j int) bool { return segs[i].Key < segs[j].Key })
		return map[string]any{"op": "weights", "segments": segs}
	}
	if err := sendWithFile(uc, held(), nil); err != nil {
		return err
	}
	for {
		m, f, err := readWithFile(uc)
		if err != nil {
			if errors.Is(err, io.EOF) {
				return nil
			}
			return err
		}
		if f != nil && m.Op != "put" {
			f.Close()
			return fmt.Errorf("a descriptor came with %q", m.Op)
		}
		switch m.Op {
		case "keep":
			e.mu.Lock()
			if e.p == p {
				e.keepWeightsLocked(m.Keys)
			}
			e.mu.Unlock()
			err = sendWithFile(uc, held(), nil)
		case "segment":
			var d *os.File
			if d, err = e.segmentCopy(m.Key); err != nil {
				return err
			}
			err = sendWithFile(uc, map[string]any{"op": "segment", "key": m.Key}, d)
			d.Close()
		case "put":
			if err = e.putSegment(p, m, f); err != nil {
				return err
			}
			err = sendWithFile(uc, map[string]any{"op": "kept", "key": m.Key}, nil)
		default:
			err = fmt.Errorf("unknown op %q (keep, segment, put)", m.Op)
		}
		if err != nil {
			return err
		}
	}
}

// putSegment keeps f as the segment m names, in the place of one with the same key.
func (e *Service) putSegment(p *proc, m *weightsMsg, f *os.File) error {
	if f == nil {
		return fmt.Errorf("put %s: no descriptor", m.Key)
	}
	bytes, err := f.Seek(0, io.SeekEnd) // what a dma-buf and a memfd both answer with their size
	if err != nil || bytes < 1 || m.Key == "" {
		f.Close()
		return fmt.Errorf("put %q: not a piece of memory with a key (%d bytes, %v)", m.Key, bytes, err)
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.p != p { // the last words of a process that is gone: what it held may have been dropped since
		f.Close()
		return fmt.Errorf("put %s: its process has ended", m.Key)
	}
	if old := e.weights[m.Key]; old != nil {
		old.f.Close()
	}
	if e.weights == nil {
		e.weights = map[string]*segment{}
	}
	e.weights[m.Key] = &segment{f: f, on: m.On, bytes: bytes, sum: m.Sum}
	return nil
}

// segmentCopy is a descriptor of a segment for the caller to close: the send does not hold up the service.
func (e *Service) segmentCopy(key string) (*os.File, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	g := e.weights[key]
	if g == nil {
		return nil, fmt.Errorf("segment %q: not kept", key)
	}
	d, _, errno := syscall.Syscall(syscall.SYS_FCNTL, g.f.Fd(), syscall.F_DUPFD_CLOEXEC, 0)
	if errno != 0 {
		return nil, fmt.Errorf("segment %s: %w", key, errno)
	}
	return os.NewFile(d, "segment"), nil
}

// sendWithFile writes v as a JSON line, with f's descriptor beside it (nil: none).
func sendWithFile(uc *net.UnixConn, v any, f *os.File) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	b = append(b, '\n')
	uc.SetWriteDeadline(time.Now().Add(30 * time.Second))
	if f != nil {
		n, _, err := uc.WriteMsgUnix(b, syscall.UnixRights(int(f.Fd())), nil)
		if err != nil {
			return err
		}
		b = b[n:]
	}
	_, err = uc.Write(b)
	return err
}

// readWithFile reads one JSON line and the descriptor that came beside it (nil: none). The next line comes only
// after the answer to this one, so nothing of it can be read here.
func readWithFile(uc *net.UnixConn) (m *weightsMsg, f *os.File, err error) {
	defer func() {
		if err != nil && f != nil {
			f.Close()
			f = nil
		}
	}()
	var line []byte
	buf, oob := make([]byte, 64<<10), make([]byte, syscall.CmsgSpace(4))
	for len(line) == 0 || line[len(line)-1] != '\n' {
		n, oobn, _, _, err := uc.ReadMsgUnix(buf, oob)
		if oobn > 0 {
			fds, perr := descriptors(oob[:oobn])
			for _, d := range fds {
				if f == nil && perr == nil {
					f = os.NewFile(uintptr(d), "segment")
				} else {
					syscall.Close(d)
					perr = errors.New("more than one descriptor with a line")
				}
			}
			if perr != nil {
				return nil, f, perr
			}
		}
		if err != nil {
			return nil, f, err
		}
		if n == 0 {
			return nil, f, io.EOF
		}
		if line = append(line, buf[:n]...); len(line) > 16<<20 {
			return nil, f, errors.New("a line of more than 16 MB")
		}
	}
	m = &weightsMsg{}
	if err := json.Unmarshal(line, m); err != nil {
		return nil, f, fmt.Errorf("malformed line: %w", err)
	}
	return m, f, nil
}

func descriptors(oob []byte) ([]int, error) {
	msgs, err := syscall.ParseSocketControlMessage(oob)
	if err != nil {
		return nil, err
	}
	var fds []int
	for i := range msgs {
		d, err := syscall.ParseUnixRights(&msgs[i])
		if err != nil {
			return fds, err
		}
		fds = append(fds, d...)
	}
	return fds, nil
}
