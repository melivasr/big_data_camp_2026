# Warm-up: Best Practices for Prompts

> Transcripción en Markdown de la presentación `d1-0-warm-up-best-practices-for-prompts.pdf`
> (Costa Rica Big Data School 2026, día 1). El texto de las diapositivas se deja en inglés,
> como en el original, para poder copiar los prompts tal cual. El notebook que corre la
> actividad es [`notebooks/00_warmup_prompts.ipynb`](../notebooks/00_warmup_prompts.ipynb) y sus
> resultados están en [`00_warmup_prompts_resultados.pdf`](00_warmup_prompts_resultados.pdf).

**Monday · Hands-on warm-up**: turn a Wikipedia paragraph into a graph with an AI assistant.

- Charlie Dey · Texas Advanced Computing Center
- Je'aime Powell · Omnibond Systems LLC · Elizabeth City State University

Prompt → Code → Graph. *Work in pairs · The assistant is on.*

---

## 2. Our goal: learn to write strong prompts

1. **Work in pairs.** Meet your partner. Sit together.
2. **Write prompts.** You write the prompts. The assistant writes the code.
3. **Check every result.** Compare each answer with what you expect.

> You do not need to know NetworkX or NLP.

---

## 3. Four rounds, with one best practice in each

| Round | You ask the assistant to | Best practice |
|---|---|---|
| 1 | Get a paragraph from Wikipedia | Be specific about the input |
| 2 | Find the facts in the paragraph | Say the output format and give an example |
| 3 | Build a graph from the facts | Give the assistant a way to check |
| 4 | Merge names for the same thing | Ask for an explanation, then you decide |

> In every round: write the prompt, read the answer, check the result.

---

## 4. Vocabulary: AI is a big word with smaller parts

Artificial intelligence (AI) ⊃ Machine learning ⊃ Language models (LLMs). Chat assistants use LLMs.

- **AI:** software that does tasks that usually need human thinking.
- **Machine learning:** software that learns patterns from examples.
- **Language model:** a model that learns from text and predicts the next token.

> Your coding assistant is built on a language model.

---

## 5. Words we use this week

| Word | What it means |
|---|---|
| Model | A program trained on data. It turns an input into an output. |
| Prompt | The text you give a model: your request and its context. |
| Assistant | An app that uses a model to help you write text or code. |
| Agent | An assistant that can use tools and take steps on its own. |
| Context | All the text the model can see now: prompt, chat, and files. |
| Hallucination | An answer that sounds right but is wrong or made up. |

> Tokens, vectors, and attention come in the lectures.

---

## 6. An assistant answers. An agent takes steps.

- **Assistant:** You ask → The model answers → You read and check
- **Agent:** Goal → Plan → Use a tool (run code) → Check → *repeat from Plan until the goal is done*

> In this warm-up you are the checker. Read every step.

---

## 7. The prompt recipe: a strong prompt has up to seven parts

| Part | Ask yourself |
|---|---|
| Goal | What do I want at the end? |
| Context | What does the assistant need to know? |
| Input | What am I giving it? |
| Output | What should come back, and in what format? |
| Rules | What must it do? What must it not do? |
| Example | What does a good answer look like? |
| Check | How will I know it worked? |

> Use the parts that matter. A short prompt can be strong too.

---

## 8. The same request, written two ways

**Weak:** Make a graph from this text.
*Which tool? Which facts? What should a node be? How do I check it?*

**Strong:**
- **Goal:** Build a directed graph.
- **Context:** I use Python and NetworkX.
- **Input:** the list of facts below.
- **Output:** a picture with a label on each arrow.
- **Rules:** one node for each name. Use only these facts.
- **Check:** print the number of nodes and edges.

---

## 9. Round 1: Get a paragraph from Wikipedia

*Best practice: be specific about the input. Use your own topic.*

```text
Write Python code that gets the first paragraph of the English Wikipedia article "Arenal Volcano".
Use the requests library.
Print the paragraph.
```

**No internet?** Copy one paragraph of four to six sentences from Wikipedia. Paste it into your code as a text string.

> Check: is it the right article? Is the paragraph complete?

---

## 10. Round 2: Find the facts

*Best practice: say the output format and give one example.*

```text
Read the paragraph below.
Find the facts. Write each fact as a tuple: (subject, relation, object).
Use only the text. Keep each relation to one to three words.
Return a Python list.
Example: ("Arenal", "is a", "volcano")
Paragraph: [paste your paragraph here]
```

> Check: count the facts. Is each one really in the paragraph?

---

## 11. Round 3: Build the graph

*Best practice: give the assistant a way to check its own work.*

```text
Write Python code with NetworkX.
Build a directed graph from the list of facts below.
Use one node for each subject and object.
Use the relation as the label on the edge.
Draw the graph.
Print the number of nodes and the number of edges.
Facts: [paste your list here]
```

> Predict first: how many edges should you see?

---

## 12. Round 3 · Check the graph against your list

- **Count the facts:** how many are in your list?
- **Read the printout:** how many edges did the code print?
- **If they differ:** find out why. Two facts can join the same two nodes.

> Also look at the picture. Does each arrow point the right way?

---

## 13. Round 4: One thing can have many names

`Arenal`, `Arenal Volcano` and `the volcano` → **one node, not three:** `Arenal Volcano`.

Also: plural words (eruption, eruptions) and synonyms (car, automobile).

> In a graph, three nodes for one thing is a mistake.

---

## 14. Round 4 · NLP can help find names that mean the same

NLP is natural language processing: software that works with human language.

- **Clean the words:** use lowercase. Remove "the". Use the singular form.
- **Use a synonym list:** a dictionary such as WordNet lists words with the same meaning.
- **Compare meanings:** turn words into numbers (vectors) and see which are close. You learn this on Tuesday.

> Start simple. Add the next idea only if you need it.

---

## 15. Round 4a: Find names that mean the same

*Best practice: ask for a report first. Do not merge yet.*

```text
Write Python code that finds nodes in my graph that name the same thing.
Use NLP: lowercase the names, remove "the", use the singular form, and check synonyms.
Do not merge anything yet.
Print a table with three columns: node A, node B, and the reason.
The graph is in the variable G.
```

**Check:** read every row. Would you merge this pair? Why, or why not?

> Predict first: which pairs do you expect to see?

---

## 16. Round 4b: Merge only the pairs you approve

*Best practice: you decide. The assistant does the work.*

```text
Merge these pairs in the graph G: [paste the pairs you approve].
Keep one node name for each pair.
Print the number of nodes before and after.
Tell me if a merge creates an arrow from a node to itself.
```

**Careful:** a wrong merge is worse than a missing merge. Example: "bank" of a river and "bank" for money.

> Predict first: how many nodes will be left?

---

## 17. Wrap-up: Compare the graph before and after

- **Nodes:** fewer nodes after the merge? Write both numbers.
- **Edges:** did any edges disappear? Two edges may have become one.
- **Loops:** is there an arrow from a node to itself? Check it.

> Is the graph now closer to the paragraph, or further from it?

---

## 18. Share: Show your graph to another pair

- **Which prompt worked best?** What made it clear?
- **Where did it go wrong?** Which fact or merge was wrong?
- **What would you change?** Which part of your prompt would you improve?

> Two minutes. Then we share with the room.

---

## 19. Best practices for building prompts

1. Start with the goal.
2. Give the context and the input.
3. Say the output format.
4. Show one example.
5. Set rules: what to do, and what not to do.
6. Ask for one task in each prompt.
7. Ask for a plan or an explanation.
8. Check the result. Change one thing at a time.

> In teaching sessions the assistant is off. In build blocks it helps with plumbing.

---

## 20. Next: Now we look inside the assistant

**What happens when you press Enter?**

> The assistant is off for the next lecture.
