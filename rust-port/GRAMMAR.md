# Answers that follow a grammar or a JSON schema

`generate` and `serve` can restrict an answer to a [GBNF grammar](https://github.com/ggml-org/llama.cpp/blob/b13735/grammars/README.md) or a JSON schema. The implementation is in `src/grammar/`, in Rust, without a library.

> **The model has to know the format.** The grammar only forbids tokens. A model that was not told what to write produces valid JSON with poor content. In chat requests the service therefore shows a JSON schema to the model, in the place that Mistral's own chat template has for it. In 20 prompts that did not describe their format, with four answers each, 76 of 80 answers had the right content with it and 52 without. The schema costs prompt tokens, about as many as its text has as JSON, and they count towards `prompt_tokens` and the context. A different schema in the next turn also means that the conversation is read again from its first message. Switch this off with `"schema_in_prompt": false`.
>
> Nothing is added for a GBNF grammar, for `json_object`, in `/v1/completions` and in `generate`. Describe the format yourself there.

```json
{"messages":[{"role":"user","content":"Invoice 7: two lamps, 49 euros. Answer with JSON: {\"item\":text,\"count\":integer}"}],
 "response_format":{"type":"json_schema","json_schema":{"name":"item","schema":{
   "type":"object","properties":{"item":{"type":"string"},"count":{"type":"integer"}},"required":["item","count"]}}}}
```

In the service these are fields of the request. In a `generate` request they are fields of an object `constraint`.

| Field | Meaning |
| --- | --- |
| `grammar` | GBNF text with a rule `root` |
| `json_schema` | A JSON schema |
| `response_format` | `{"type":"text"}`, `{"type":"json_object"}` or `{"type":"json_schema","json_schema":{"schema":...}}` |
| `constrain` | `answer` (default) leaves the part between `[THINK]` and `[/THINK]` free. `all` begins with the first token, so the model cannot think unless the grammar names these tokens |
| `grammar_triggers` | Free text until one of these appears, then the grammar, which begins with the trigger itself. A text, a token ID, or `{"pattern":"..."}` that matches 1 to 256 characters |
| `lenient` | Accept a schema with keywords that cannot be enforced, and ignore them |
| `ordered_keys` | Keys only in the order of the schema. Otherwise any order fits |
| `standard_defaults` | See [below](#json-schema) |
| `json_spaces` | The most spaces, tabs and line breaks between two parts of JSON, 0 to 256. Default 64 |
| `schema_in_prompt` | Only in chat requests: show the schema to the model. Default `true` |

Only one of `grammar`, `json_schema` and `response_format` can be used.

## What you get

* **An invalid grammar is an error**, status 400, before anything runs. It is never ignored. Messages name a place and a keyword, never the contents.
* **The model is asked first.** Its token stays if it fits. An answer that fits by itself is therefore not changed.
* **Greedy answers** otherwise take the best token that fits. **Sampled answers** draw again, among the tokens that fit and that the first draw could have returned. This gives exactly the free distribution under the condition that the token fits. If there is no such token, the sampling limits apply again to the best 32 that fit (with `top_k`: that many).
* **Drafting goes on.** Guesses that do not fit, or that take too much work to check, are dropped, the rest are confirmed as usual. Replacement draws depend only on seed, position and token, so the same answer comes out with and without drafting.
* **Guesses from the grammar** (`MOENET_GRAMMAR_DRAFTS=1`, off by default, needs a drafter). In JSON that follows a schema, and in calls of tools, keys, colons, brackets and opening quotes up to the next free value are nearly certain. They replace the drafter's guesses or follow them, up to seven guesses in all. Spaces and line breaks are copied from the answer so far. In other grammars only bytes without an alternative are guessed. The model checks every guess, so a wrong one costs a row and changes nothing. In 135 recorded answers, with a simulated drafter, 9 to 12% more tokens came from each round. The speed on cards has not been measured yet.
* **The answer can end only where the grammar can.** `finish_reason` `length` means that the limit came first: do not parse such an answer. A grammar that needs too much work, or that leads to a place where no token fits, ends the answer with an error.
* Reports and logs contain counts only: tokens checked and replaced, guesses dropped and added.

Scores are read from the card only for a token that does not fit, one row of 1 MiB.

## JSON schema

| | Supported |
| --- | --- |
| Any | `type` (also a list), `enum`, `const`, `anyOf`, `allOf`, `$ref` to `#/...` (also recursive). `oneOf`, `not` and `if` with `then` and `else`, if the parts to turn around are made of `type`, `enum`, `const`, `required`, `properties`, `additionalProperties`, `items`, `contains`, `pattern`, limits, common formats, `anyOf`, `allOf`, `not` and `$ref` |
| Object | `properties`, `required`, `additionalProperties`, `minProperties`, `maxProperties`, `patternProperties`, `dependentRequired`, `dependentSchemas`, `dependencies`. `propertyNames`; beside other keys only with `pattern`, `format`, `minLength` and `maxLength` |
| Array | `items`, `prefixItems`, `additionalItems`, `minItems`, `maxItems`. `contains`, once per array, with `minContains` 0 or 1 and without `maxContains`, `prefixItems` or `uniqueItems`. `uniqueItems` for items from a list of values |
| String | `minLength`, `maxLength`, `pattern` (several of them together as well), `format` `date`, `time`, `date-time`, `duration`, `uuid`, `ipv4`, `ipv6`, `hostname`, `email`, `idn-email`, `idn-hostname`, `uri`, `uri-reference`, `iri`, `iri-reference`, `uri-template`, `json-pointer`, `relative-json-pointer`, `regex`, each a little stricter than its standard. Patterns can have `^` and `$` anywhere, and lookahead directly after a `^` at the beginning |
| Number | `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf` |

A keyword that is not in this table and would change what is valid is refused by name, and so are combinations that cannot be enforced together. Unknown keywords and unknown names in `format` have no effect, as in the standard. **Look at `ignored_schema_keywords` in the answer** (`constraint.ignored` in the output of `generate`): it names up to 32 of them, so a typing error such as `requierd` is visible. Names that begin with `x-` are not listed.

The result can be a little narrower than the schema. Without `type`, `properties` means an object and `items` a list. With `maxProperties`, only keys that the schema names appear.

**Two defaults are those of llama.cpp, not of the standard.** If a schema has `properties` and nothing about other keys, no other key can appear. If it has `prefixItems` and nothing about further items or `minItems`, exactly these items appear. Every such answer is also valid under the standard. `"standard_defaults": true` allows more keys and items, and shorter lists.

Between the parts of JSON up to 64 spaces, tabs or line breaks can stand. Raise `json_spaces` if you need very deep indentation. Numbers have up to 64 digits before the point. No key appears twice among the named ones. Repeated names are possible among other keys.

## Limits for the length of an answer

Limits can be large. They are counted, not written out: 950 and 100,000 words need the same small program and about 10 µs for a token. They hold for the answer. What the model thinks before it does not count, unless `constrain` is `all`.

```
root  ::= word (space word){649,949}
word  ::= [^ \t\r\n]{1,40}
space ::= [ \t\r\n]{1,4}
```

* This means 650 to 950 words. Give `word` and `space` an end as well. Otherwise a model that may not begin another word can go on with the last one, and nothing stops it but the context.
* It must be clear where one word ends. With `(word space?){650,950}` every letter could begin a new word. Such an answer ends after a few hundred characters with an error that says so.
* In a schema use `minLength`, `maxLength` (characters), `minItems` and `maxItems`, or count words with `"pattern":"^\\S{1,40}(\\s\\S{1,40}){649,949}$"`. Several patterns for one string, together with `minLength` or `maxLength`, are refused before the answer begins when they get too large. Two short patterns worked with a `maxLength` of 2,000 and not with 3,000. One pattern has no such limit in practice.
* Tell the model the limit too. At the upper limit the answer ends in the middle of its thought, and below the lower one it has to go on when it wanted to stop.

## Tools

A chat request can offer functions in `tools`, in the form of OpenAI's interface. The model is shown their names, descriptions and parameters in its own format. A call must name one of them, and its arguments follow the schema in `parameters`.

| Field | Meaning |
|---|---|
| `tool_choice` | `auto` (default): text or calls. `required`: at least one call. `{"type":"function","function":{"name":...}}`: a call of this function. `none`: no calls, and the tools are not shown |
| `parallel_tool_calls` | `false`: at most one call in an answer. Default `true` |
| `strict` in a function | Refuse the request if its schema has keywords that cannot be enforced. Otherwise they are ignored and named in `ignored_schema_keywords` |

Calls arrive in `tool_calls` with `finish_reason` `tool_calls`. In a stream, the first part of a call has its name and the others add to its arguments. Send the results back as messages with the role `tool` and the `tool_call_id` of the call. Tools cannot be combined with a grammar or a schema in one request.

The service does not run anything. Check arguments before you use them: they have the right form, but the model chose their contents.

## Differences from llama.cpp

* Control tokens appear only where the grammar names them by ID or `<name>`. They are not text, and `!<[ID]>` does not include them. It does include tokens with only a part of a character.
* A repeated part that may be empty, such as `(a?)*`, is allowed. llama.cpp refuses it as left recursion.
* Left recursion is always refused. llama.cpp misses it behind some parts that may be empty.
* A grammar that no text, or only the empty one, can satisfy is refused.
* Repetitions can be larger than 2,000.
* A branch that can never be completed is not started.
* Bytes that UTF-8 does not have (F5 to FF) never fit.
* Keys may come in any order.

## Limits

A grammar or schema has at most 256 KiB and 262,144 program states. The work for a token and for an answer is counted in steps, not in time, and grows with the length of the answer, so the same request always ends in the same way.
