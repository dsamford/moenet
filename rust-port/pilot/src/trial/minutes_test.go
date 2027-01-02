package solution

import "encoding/json"

func trialCall(_ string, raw []json.RawMessage) (any, []any) {
	var log []int64
	var queries [][2]int
	trialRead(raw[0], &log)
	trialRead(raw[1], &queries)
	value := minutes(log, queries)
	return value, []any{log, queries}
}
