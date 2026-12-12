# What Happens When You Hit Enter

> Transcripción en Markdown de la presentación `d1-0-what happens qhen you hit enter. MARTES.pdf`
> (Costa Rica Big Data School 2026, lunes, una hora). El texto de las diapositivas se deja en
> inglés, como en el original, para poder copiar los prompts y el código tal cual. Sigue un solo
> prompt por seis etapas: wrap → tokenize → embed → attend → score → decode.

## 1. What Happens When You Hit Enter

Monday · One-hour walkthrough

Follow a single prompt from text to generated tokens

Charlie Dey · Texas Advanced Computing Center  
Je’aime Powell · Omnibond Systems LLC · Elizabeth City State University

- Prompt
- Token IDs
- Next token

> What do volcanoes make?

---

## 2. Follow six stages from prompt to next token
*MONDAY · THE PROCESS*

The app prepares the input. The model calculates scores. The decoder picks and appends one token.

1 Wrap -> 2 Tokenize -> 3 Embed -> 4 Attend -> 5 Score -> 6 Decode
- 6 Decode -> 3 Embed: Append the ID and continue with the longer prefix

> 00–05 map · 05–25 wrap and tokenize · 25–41 embed and attend · 41–57 score and generate · 57–60 recap

---

## 3. The model receives a wrapped conversation
*STAGE 1 · WRAP*

- **System instruction**  
  Answer briefly.
- **Earlier turns**  
  Topic?  
  Volcanoes make ash.
- **New question**  
  What do volcanoes make?

> Our toy wrapper uses visible role markers. Chat templates define the actual format.

---

## 4. Challenge 1 · Wrap the user’s message
*CHALLENGE 1 · WRAP*

Paste this prompt into your coding assistant.

```text
Write build_prompt(system, history, user). Put [SYSTEM] and its text on the first line. Add each (role, text) from history as [ROLE] text on a new line. Add one [USER] line for the new question. End with [ASSISTANT] on its own line. Use the starter variables, save the string as prompt, and print it.
```

**Check:** The first line is [SYSTEM] Answer briefly. The final line is [ASSISTANT].

> Discuss · Which parts of the prompt came from the application?

---

## 5. Give every turn a role
*REFERENCE 1 · WRAP*

```python
def build_prompt(system, history, user):
    lines = [f"[SYSTEM] {system}"]
    lines += [f"[{role}] {text}" for role, text in history]
    lines += [f"[USER] {user}", "[ASSISTANT]"]
    return "\n".join(lines)

prompt = build_prompt(system, history, user)
print(prompt)
```

Keep prompt for tokenization. The final marker is the location where our example starts generating.

---

## 6. Frequent neighbors become larger pieces
*STAGE 2 · TOKENIZE*

Learn two byte-pair encoding (BPE) merge rules from the toy corpus “ash ash ash ash lava soil.”

- `a` `s` `h` — Before merging · a + s appears 4 times
- `as` `h` — After merge 1 · as + h appears 4 times
- `ash` — After merge 2 · ash is one token

> At inference time the tokenizer replays saved merge rules. The vocabulary stays fixed.

---

## 7. Challenge 2 · Apply BPE merges and assign IDs
*CHALLENGE 2 · TOKENIZE*

Paste this prompt into your coding assistant.

```text
Write tokenize(prompt, merges, vocab). Use re.findall(pattern, prompt) to split text and preserve role markers. For each other chunk, start from its characters and replay the merges left to right, one merge rule at a time. Map the resulting pieces to IDs. Return pieces and ids, and save both for Challenge 3.
```

**Check:** 60 IDs. History contains one ash token (ID 59). The final token is [ASSISTANT] (ID 2).

> Discuss · What stays the same if a known token appears twice?

---

## 8. Replay the two merge rules

*REFERENCE 2 · TOKENIZE*

```python
def tokenize(prompt, merges, vocab):
    pieces = []
    for chunk in re.findall(pattern, prompt):
        if chunk in special:
            pieces.append(chunk)
            continue
        parts = list(chunk)
        for a, b in merges:
            merged, i = [], 0
            while i < len(parts):
                pair = tuple(parts[i:i + 2])
                match = pair == (a, b)
                merged.append(a + b if match else parts[i])
                i += 2 if match else 1
            parts = merged
        pieces.extend(parts)
    return pieces, [vocab[p] for p in pieces]

pieces, ids = tokenize(prompt, merges, vocab)
```

Keep ids in order. The same piece always maps to the same ID.

---

## 9. Each ID selects a row of the embedding table

*STAGE 3 · EMBED*

- **Token**: ash is a piece of text in the wrapped conversation.
- **Token ID**: 59 is this piece’s row index in our toy vocabulary.
- **Embedding**: [1, 1] is the toy row. Real model embeddings are learned.

> The array keeps one row for every token position, in the same order.

---

## 10. Challenge 3 · Look up a row for each ID

*CHALLENGE 3 · EMBED*

Paste this prompt into your coding assistant.

```text
Write embed(ids, E). Use every ID to select its row from the starter NumPy table E, in the original order. Return a 2D array. Save it as X and print X.shape, the row for the piece ash, and the final row.
```

**Check:** X.shape = (60, 2). The ash row is [1, 1]. The last row is [1, 0].

> Discuss · How can identical lookup rows acquire different meanings in context?

---

## 11. The IDs become a matrix of token rows

*REFERENCE 3 · EMBED*

```python
def embed(ids, E):
    return E[np.asarray(ids, dtype=int)]

X = embed(ids, E)
i = pieces.index("ash")
print(X.shape, X[i], X[-1])
```

Keep X. Attention will use the last row and every eligible earlier row.

---

## 12. The last position attends to the prefix

*STAGE 4 · ATTEND*

For one toy attention head, the final row supplies q, and the second coordinate supplies each key and value.

- Final position -> Keys and scores -> Attention weights
- Weighted sum of the values -> context for scoring the next token

> The toy uses one scalar key per token. Wednesday computes the causal rule in more detail.

---

## 13. Challenge 4 · Mix values with one attention row

*CHALLENGE 4 · ATTEND*

Paste this prompt into your coding assistant.

```text
Write attend(X) for the last position. Use its first coordinate as q and all second coordinates as both keys and values. Apply stable softmax to q times the keys. Return the weights and their dot product with the values. Save that dot product as context. Print the highest-weight piece and its weight.
```

**Check:** Top piece is ash. Its weight and the context are both about 0.044.

> Discuss · Why does ash have the largest weight in this example?

---

## 14. The attention weights sum to one

*REFERENCE 4 · ATTEND*

```python
def attend(X):
    q = X[-1, 0]
    keys = values = X[:, 1]
    scores = q * keys
    exp_scores = np.exp(scores - scores.max())
    weights = exp_scores / exp_scores.sum()
    return weights, float(weights @ values)

weights, context = attend(X)
print(pieces[int(np.argmax(weights))], round(context, 3))
```

The toy values are zero everywhere except at ash, so its weight equals the context.

---

## 15. The model scores the candidates
*STAGE 5 · SCORE*

- **Final state**: The toy combines attention context with one coordinate from the last row.
- **Logits**: A fixed output matrix turns this state into four scores.
- **Probabilities**: Softmax assigns probability to each candidate in the same order.

> Our decoder can pick the highest score or draw from the probability distribution.

---

## 16. Challenge 5 · Turn scores into probabilities
*CHALLENGE 5 · SCORE*

Paste this prompt into your coding assistant.

```text
Write score_next(X, context, W_out). Multiply [context, X[-1, 1]] by W_out to get one logit per candidate in order. Apply stable softmax and return logits and probabilities. Print both and keep the function for the generation loop.
```

**Check:** Probabilities in candidate order: [0.338, 0.271, 0.217, 0.174].

> Discuss · Which candidate would greedy decoding choose?

---

## 17. Softmax preserves the order of the scores
*REFERENCE 5 · SCORE*

```python
def score_next(X, context, W_out):
    state = np.array([context, X[-1, 1]])
    logits = state @ W_out
    mass = np.exp(logits - logits.max())
    return logits, mass / mass.sum()

logits, probs = score_next(X, context, W_out)
print(logits.round(3), probs.round(3))
```

Keep score_next. The same matrix scores candidates again after the prefix grows.

---

## 18. Each choice changes the next model input
*STAGE 6 · DECODE*

| Prefix ends with | Greedy chooses | Next action |
| --- | --- | --- |
| [ASSISTANT] | ash | Append the ID for ash |
| [ASSISTANT] ash | [END] | Append the stop ID and finish |

> Greedy selects the highest score. Sampling can produce a different continuation.

---

## 19. Challenge 6 · Append a token and run again
*CHALLENGE 6 · DECODE*

Paste this prompt into your coding assistant.

```text
Write generate(ids, E, W_out, candidates, vocab, max_new=4). Copy ids. Each step, call embed, attend, and score_next with the current prefix, then choose the highest-probability candidate. Append its ID and record the token. Stop when you append [END] or reach the limit. Return the new tokens.
```

**Check:** New tokens: ['ash', '[END]']. The displayed answer is ash.

> Discuss · Where does the first generated ID become input to the next step?

---

## 20. Append the ID, then score the longer prefix
*REFERENCE 6 · DECODE*

```python
def generate(ids, E, W_out, candidates, vocab, max_new=4):
    prefix, generated = list(ids), []
    for _ in range(max_new):
        X = embed(prefix, E)
        _, context = attend(X)
        _, probs = score_next(X, context, W_out)
        token = candidates[int(np.argmax(probs))]
        prefix.append(vocab[token])
        generated.append(token)
        if token == "[END]":
            break
    return generated

print(generate(ids, E, W_out, candidates, vocab))
```

**Reference trace:** ash, then [END]. Treat [END] as a stop marker when displaying the answer.

---

## 21. Can you trace the answer back to the prompt?
*MONDAY · RECAP*

- **Text becomes IDs**: Wrap the conversation, replay merge rules, and map pieces to integer IDs.
- **IDs become scores**: Look up token rows, combine information across the prefix, and score candidate tokens.
- **One token extends the prefix**: Decode a token and append it. Repeat until the stopping rule fires.

> Exit check · Which stage uses the vocabulary, and which stage uses the prefix to score the next token?
