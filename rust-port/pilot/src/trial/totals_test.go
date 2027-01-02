package solution

import "encoding/json"

func trialCall(fn string, raw []json.RawMessage) (any, []any) {
	if fn == "observed" {
		var value *int64
		trialRead(raw[0], &value)
		seen := observed(value)
		return seen, []any{value}
	}
	var pairs [][2]json.RawMessage
	trialRead(raw[0], &pairs)
	rows := make([]Reading, len(pairs))
	for i, p := range pairs {
		trialRead(p[0], &rows[i].ID)
		trialRead(p[1], &rows[i].Tenths)
	}
	result := totals(rows)
	var value []any
	if result != nil {
		value = []any{}
	}
	for _, r := range result {
		value = append(value, []any{r.ID, r.SumInTenths, r.ObservedCount})
	}
	after := make([]any, len(rows))
	for i, r := range rows {
		after[i] = []any{r.ID, r.Tenths}
	}
	return value, []any{after}
}
