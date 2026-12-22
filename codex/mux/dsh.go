package mux

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"time"
)

// dsh is the daemon that gives every program its place: it knows the room of this machine and of the others, and what
// it promised to whom (nm-z/dsh, docs/placement.md, messages of version 1). One line of JSON asks, one line answers.
type dsh struct {
	socket string
	within time.Duration // how long the answer to `place` is waited for
}

const (
	dshVersion     = 1
	dshPlaceWithin = 10 * time.Second
	dshWithin      = 30 * time.Second // any other answer
	dshOfferAgain  = 2 * time.Second  // the first pause before a service is offered again; it doubles to a minute
)

// dshSocket is where the daemon of this user listens.
func dshSocket() string {
	dir := os.Getenv("XDG_RUNTIME_DIR")
	if dir == "" {
		dir = fmt.Sprintf("/run/user/%d", os.Getuid())
	}
	return filepath.Join(dir, "nates-dsh.sock")
}

// dshAnswer is what mux reads of an answer.
type dshAnswer struct {
	OK     bool     `json:"ok"`
	Error  string   `json:"error"`
	Text   string   `json:"text"`
	Target string   `json:"target"` // the machine that gave the lease
	Here   bool     `json:"here"`
	Lease  string   `json:"lease"`
	GPUs   []string `json:"gpus"`   // the dies the lease holds, by their address on the bus
	Socket string   `json:"socket"` // leads to the daemon of that machine
}

// noAnswer: nobody gives places here. The daemon does not run, says nothing in time, or is older than the message.
type noAnswer struct{ why string }

func (e noAnswer) Error() string { return "dsh: " + e.why }

// refusal is the daemon's no, in its own words, with the numbers behind it.
type refusal struct{ code, text string }

func (e refusal) Error() string { return e.text }

// ask says one message and gives its answer, or a noAnswer, or a refusal.
func (d dsh) ask(message map[string]any, within time.Duration) (*dshAnswer, error) {
	conn, _, answer, err := dshOpen(d.socket, message, within)
	if err != nil {
		return nil, err
	}
	conn.Close()
	return answer, nil
}

// dshOpen is ask for a message that takes its connection: what comes after the answer belongs to the caller.
func dshOpen(socket string, message map[string]any, within time.Duration) (net.Conn, *bufio.Reader, *dshAnswer, error) {
	ends := time.Now().Add(within)
	conn, err := net.DialTimeout("unix", socket, within)
	if err != nil {
		return nil, nil, nil, noAnswer{err.Error()}
	}
	conn.SetDeadline(ends)
	message["v"], message["id"] = dshVersion, 1
	br := bufio.NewReader(conn)
	var line []byte
	if _, err = conn.Write(append(mustJSON(message), '\n')); err == nil {
		line, err = br.ReadBytes('\n')
	}
	var answer dshAnswer
	if err == nil {
		err = json.Unmarshal(line, &answer)
	}
	switch {
	case errors.Is(err, os.ErrDeadlineExceeded):
		err = noAnswer{fmt.Sprintf("no answer within %s", within)}
	case err != nil:
		err = noAnswer{err.Error()}
	case answer.OK:
		conn.SetDeadline(time.Time{})
		return conn, br, &answer, nil
	case answer.Error == "unknown_op" || answer.Error == "bad_version":
		err = noAnswer{answer.Text}
	default:
		err = refusal{answer.Error, answer.Text}
	}
	conn.Close()
	return nil, nil, nil, err
}

// giveBack ends a lease that no program has.
func (s *Server) giveBack(lease string) {
	if lease == "" {
		return
	}
	if _, err := s.dsh.ask(map[string]any{"op": "end", "lease": lease}, dshWithin); err != nil {
		s.logf("lease %s: %v", lease, err) // it ends by itself when nothing is started with it
	}
}

// offerName is the name under which the daemon knows that a mux has a service, so that only its machine is asked.
func offerName(service string) string { return "mux/" + service }

// offer tells the daemon that this mux has a service, for as long as mux runs. The daemon leads the mux of another
// machine to the service socket then (answerMux).
func (s *Server) offer(e *Service) {
	pause := dshOfferAgain
	for !s.quitting() {
		message := map[string]any{"op": "offer", "service": offerName(e.name), "socket": s.cfg.Socket}
		if len(s.cfg.Fleet) > 0 {
			message["for"] = s.cfg.Fleet
		}
		if conn, br, _, err := dshOpen(s.dsh.socket, message, dshWithin); err == nil {
			pause = dshOfferAgain
			e.setOffered(true)
			gone := make(chan struct{})
			go func() {
				select {
				case <-s.quit:
				case <-gone:
				}
				conn.Close()
			}()
			br.ReadByte() // the daemon says nothing more: this ends with it
			close(gone)
			e.setOffered(false)
		}
		select {
		case <-time.After(pause):
			pause = minDur(2*pause, time.Minute)
		case <-s.quit:
		}
	}
}
