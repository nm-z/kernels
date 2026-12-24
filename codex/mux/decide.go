package mux

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"time"
)

// handleDecisions is POST /v1/decisions: a text and typed questions about it, answered by a decide service.
// The body is the one OpenRouter and Jev take: model, state, questions {KEY: {type, instructions, criteria}}.
func (s *Server) handleDecisions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w, "POST")
		return
	}
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxBodyBytes))
	if err != nil {
		writeAPIError(w, badRequest("invalid_request", "", "cannot read the request body: %v", err))
		return
	}
	var req struct {
		Model     string          `json:"model"`
		State     string          `json:"state"`
		Questions json.RawMessage `json:"questions"` // handed on as it came: the order of the labels is part of a question
	}
	if err := json.Unmarshal(body, &req); err != nil {
		writeAPIError(w, badRequest("invalid_json", "", "the body needs state (text) and questions (an object): %v", err))
		return
	}
	questions := map[string]json.RawMessage{}
	if err := json.Unmarshal(req.Questions, &questions); err != nil && len(req.Questions) > 0 {
		writeAPIError(w, badRequest("invalid_question", "questions", "questions must be an object: %v", err))
		return
	}
	svc, want := s.decider(req.Model)
	if svc == nil {
		if req.Model == "" {
			writeAPIError(w, badRequest("missing_model", "model", "model is required (this host does not have exactly one decide service)"))
		} else {
			writeAPIError(w, s.modelNotFound(req.Model))
		}
		return
	}
	if svc.kind != KindDecide {
		writeAPIError(w, badRequest("not_a_decision_model", "model", "%s answers no decisions: it is of kind %s", svc.name, svc.kind))
		return
	}
	if strings.TrimSpace(req.State) == "" {
		writeAPIError(w, badRequest("missing_state", "state", "state is required: the text that the questions are about"))
		return
	}
	if len(questions) == 0 {
		writeAPIError(w, badRequest("missing_questions", "questions", "questions has no question"))
		return
	}
	for _, key := range sortedKeys(questions) {
		var q struct {
			Type     string            `json:"type"`
			Criteria map[string]string `json:"criteria"`
		}
		if err := json.Unmarshal(questions[key], &q); err != nil {
			writeAPIError(w, badRequest("invalid_question", "questions", "question %q: %v", key, err))
			return
		}
		if q.Type != "choice" {
			writeAPIError(w, badRequest("unsupported_question", "questions", "question %q: type %q is not served, only choice", key, q.Type))
			return
		}
		if len(q.Criteria) < 2 {
			writeAPIError(w, badRequest("invalid_question", "questions", "question %q: criteria needs two choices or more, each with what it means", key))
			return
		}
	}
	conn, state := svc.currentConn()
	if conn == nil {
		writeAPIError(w, &apiError{Status: http.StatusServiceUnavailable, Type: "server_error", Code: "service_unavailable",
			Message: fmt.Sprintf("model %s is %s", svc.name, state)})
		return
	}
	got, aerr, cancelled := s.decide(r.Context(), svc, conn, req.State, req.Questions, sortedKeys(questions), want)
	if cancelled {
		return
	}
	if aerr != nil {
		writeAPIError(w, aerr)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "decisions", "model": svc.name, "answers": got.answers, "sources": nonNil(got.sources), "failed": nonNil(got.failed),
	})
}

// decider finds the decide service a request names, SERVICE or SERVICE/SOURCE. Without a name it is the only one here.
func (s *Server) decider(name string) (svc *Service, source string) {
	if name == "" {
		for _, e := range s.order {
			if e.kind != KindDecide {
				continue
			}
			if svc != nil {
				return nil, ""
			}
			svc = e
		}
		return svc, ""
	}
	if e := s.svcs[name]; e != nil {
		return e, ""
	}
	if service, source, ok := strings.Cut(name, "/"); ok {
		if e := s.svcs[service]; e != nil && e.kind == KindDecide {
			return e, source
		}
	}
	return nil, ""
}

type decided struct {
	answers map[string]json.RawMessage
	sources []string // who answered, in the order they were asked
	failed  []string // who was asked and did not answer everything, each with the reason
}

// decide runs one request on the service.
func (s *Server) decide(ctx context.Context, svc *Service, conn *svcConn, text string, questions json.RawMessage, keys []string, want string) (*decided, *apiError, bool) {
	if !acquireSlot(ctx, svc, conn, nil) {
		if ctx.Err() != nil {
			return nil, nil, true
		}
		return nil, &apiError{Status: http.StatusServiceUnavailable, Type: "server_error", Code: "service_unavailable", Message: fmt.Sprintf("model %s went down", svc.name)}, false
	}
	defer func() { <-conn.sem }()
	svc.runStarted()
	var last *LastRun
	defer func() { svc.runEnded(last) }()

	id := conn.newRunID()
	started := time.Now()
	s.hub.Publish("run.start", map[string]any{"service": svc.name, "run": string(id), "questions": len(keys)})
	got := &decided{}
	end := func(status, reason string) {
		f := map[string]any{"service": svc.name, "run": string(id), "status": status, "questions": len(keys),
			"sources": nonNil(got.sources), "failed": nonNil(got.failed), "ms": time.Since(started).Milliseconds()}
		if reason != "" {
			f["reason"] = reason
		}
		s.hub.Publish("run.end", f)
	}
	fail := func(code, why string) (*decided, *apiError, bool) {
		end("failed", why)
		return nil, &apiError{Status: http.StatusBadGateway, Type: "server_error", Code: code, Message: fmt.Sprintf("model %s: %s", svc.name, why)}, false
	}
	r := newRun(id)
	conn.addRun(r)
	defer conn.removeRun(id)
	line := map[string]any{"op": "run", "id": id, "state": text, "questions": questions, "model": nil}
	if want != "" {
		line["model"] = want
	}
	if err := conn.send(line); err != nil {
		return fail("service_unavailable", fmt.Sprintf("cannot reach the decide service: %v", err))
	}
	for {
		select {
		case <-r.sig:
			for _, m := range r.take() {
				switch m.Op {
				case "route":
					got.failed = m.Failed
					s.hub.Publish("run.route", map[string]any{"service": svc.name, "run": string(id), "trying": nonNil(m.Trying), "failed": nonNil(m.Failed)})
				case "answers":
					got.answers, got.sources, got.failed = m.Answers, m.Sources, m.Failed
					for _, key := range keys {
						if isNull(m.Answers[key]) {
							why := fmt.Sprintf("rule 5: no answer to question %q", key)
							s.logf("service %s: %s", svc.name, why)
							svc.fail(why)
							end("violation", why)
							return nil, &apiError{Status: http.StatusBadGateway, Type: "server_error", Code: "service_failed", Message: fmt.Sprintf("model %s was dropped: %s", svc.name, why)}, false
						}
					}
					last = &LastRun{Questions: len(keys), Route: m.Sources, At: time.Now()}
					end("done", "")
					return got, nil, false
				case "error":
					if m.Message == "" {
						m.Message = "the decide service reported an error"
					}
					return fail("provider_error", m.Message)
				}
			}
		case <-ctx.Done(): // the client left: tell the service and stop
			conn.send(map[string]any{"op": "cancel", "id": id})
			end("cancelled", "")
			return nil, nil, true
		}
	}
}

func sortedKeys(m map[string]json.RawMessage) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

// notChat is the answer to a chat with a service that holds none.
func notChat(svc *Service) *apiError {
	switch svc.kind {
	case KindEmbed:
		return badRequest("not_a_chat_model", "model", "%s is an embedding model: use POST /v1/embeddings", svc.name)
	case KindDecide:
		return badRequest("not_a_chat_model", "model", "%s answers typed questions about a text: use POST /v1/decisions", svc.name)
	}
	return nil
}
