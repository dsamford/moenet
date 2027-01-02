package solution

import (
	"encoding/json"
	"fmt"
	"os"
	"testing"
)

type trialTask struct {
	Mark string            `json:"mark"`
	Fn   string            `json:"fn"`
	Args []json.RawMessage `json:"args"`
}

func trialRead(raw json.RawMessage, to any) {
	if err := json.Unmarshal(raw, to); err != nil {
		panic(err)
	}
}

// Calls one function and writes what it returned. Knows no expected value.
func TestTrialCall(t *testing.T) {
	var task trialTask
	if err := json.NewDecoder(os.Stdin).Decode(&task); err != nil {
		t.Fatal(err)
	}
	value, args := trialCall(task.Fn, task.Args)
	out, err := json.Marshal(map[string]any{"value": value, "args": args})
	if err != nil {
		t.Fatal(err)
	}
	fmt.Printf("\n%s%s\n", task.Mark, out)
}
