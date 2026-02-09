# Quick Start Guide - Transformer Explainer

## Installation & Running

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run the Application
```bash
streamlit run transformer_explainer.py
```

### Step 3: Open in Browser
The app will automatically open in your default browser at `http://localhost:8501`

---

## First-Time User Journey

### 1. Start Simple
- **Input:** "The cat sat on the"
- **Settings:** 4 blocks, 4 heads, temperature 0.8
- **Goal:** Understand basic flow

### 2. Explore Embeddings
- Look at the token embedding heatmap
- See how position is encoded
- Notice the combined representation

### 3. Watch Attention
- Select Block 1, Head 1
- Observe attention patterns
- Notice causal masking (lower triangular)

### 4. Compare Multiple Heads
- Enable "Show All Attention Heads"
- See how different heads focus differently
- Some attend nearby, others far away

### 5. Observe MLP
- Check the MLP transformation
- See how it refines embeddings
- Notice the changes from input to output

### 6. Track Residual Flow
- Enable "Show Residual Connections"
- Watch how information evolves
- See progressive refinement across blocks

### 7. Generate Tokens
- Observe probability distribution
- Try different temperatures
- Experiment with top-k and top-p

---

## Key Features to Try

### Temperature Effects
```
Low (0.2):   "The cat sat on the floor" (predictable)
Medium (0.8): "The cat sat on the chair" (balanced)
High (1.5):  "The cat sat on the rainbow" (creative)
```

### Top-k vs Top-p
```
Top-k = 1:    Greedy (always picks most likely)
Top-k = 50:   Diverse but reasonable
Top-p = 0.9:  Nucleus sampling (quality + diversity)
```

### Block Depth
```
2 blocks:  Simple patterns only
6 blocks:  Good balance for learning
12 blocks: Full GPT-2 small architecture
```

---

## Example Experiments

### Experiment 1: Attention Pattern Discovery
1. Input: "The cat sat on the mat and the dog"
2. Set blocks = 6, heads = 12
3. Look at different heads in Block 3
4. **Goal:** Find which head connects "cat" and "dog" (both animals)

### Experiment 2: Temperature Sweep
1. Input: "Once upon a time"
2. Try temperature: 0.2, 0.5, 0.8, 1.0, 1.5, 2.0
3. Generate next token each time
4. **Goal:** See how randomness affects predictions

### Experiment 3: Residual Information Flow
1. Input: "The quick brown fox jumps over"
2. Set blocks = 12
3. Enable residual connections view
4. **Goal:** See how "fox" information persists through blocks

### Experiment 4: Head Specialization
1. Input: "She said hello and"
2. Look at all 12 heads in Block 6
3. **Goal:** Identify different attention patterns:
   - Local attention (nearby words)
   - Long-range attention
   - Content-based attention

---

## Understanding the Visualizations

### Embedding Heatmap Colors
- **Blue/Purple:** Low values (negative or small positive)
- **Yellow/White:** High values (large positive)
- **Red:** Medium values

**What to look for:** Patterns and structure, not absolute values

### Attention Heatmap
- **Row i, Column j:** How much position i attends to position j
- **Bright cells:** Strong attention
- **Dark cells:** Weak attention
- **Lower triangular:** Causal masking (can't see future)

**What to look for:**
- Diagonal bright line: Local attention
- Vertical bright lines: Important words everyone attends to
- Sparse patterns: Focused, specific attention

### Probability Bar Chart
- **Height:** Probability of that token
- **Color:** Visual distinction
- **Numbers:** Exact probability values

**What to look for:**
- How concentrated is the distribution?
- Multiple high-probability candidates?
- Effect of temperature/sampling on shape

---

## Common Patterns to Discover

### Attention Patterns

**1. Local Attention**
```
Bright diagonal → tokens attend to nearby words
Useful for: Grammar, local syntax
```

**2. Previous Token Attention**
```
Bright line at column -1 → attend to immediate previous word
Useful for: Bigram patterns
```

**3. Copying/Repetition**
```
Bright spots at specific past positions
Useful for: Remembering entities, names
```

**4. Semantic Attention**
```
Connecting related words (e.g., "cat" → "animal", "pet")
Useful for: Understanding meaning
```

**5. Delimiter Attention**
```
Attending to punctuation or special tokens
Useful for: Sentence boundaries, structure
```

---

## Troubleshooting

### Issue: App is slow
**Solution:** Reduce number of blocks or heads, use shorter input

### Issue: Attention patterns look random
**Solution:** This model has random weights. Real GPT-2 shows clearer patterns.

### Issue: Can't see differences between heads
**Solution:** Try longer input text (8-10 tokens), use higher block numbers

### Issue: Probabilities are too uniform
**Solution:** Lower the temperature (<0.8) for more peaked distributions

### Issue: Generated text is nonsensical
**Solution:** This is expected! Model has random weights. Focus on understanding the process.

---

## Learning Checkpoints

After 10 minutes, you should understand:
- ✅ What embeddings are
- ✅ How attention works (Query-Key-Value)
- ✅ Why masking is needed

After 30 minutes, you should understand:
- ✅ Multi-head attention benefits
- ✅ How MLPs refine representations
- ✅ Residual connections and layer norm
- ✅ Temperature and sampling strategies

After 1 hour, you should understand:
- ✅ Complete forward pass
- ✅ How blocks work together
- ✅ Different attention patterns
- ✅ Trade-offs in generation strategies
- ✅ Why Transformers are powerful

---

## Next Steps

### Deepen Understanding
1. Read the detailed README.md
2. Modify the code (try different activations)
3. Implement your own tokenizer
4. Add support for real GPT-2 weights

### Explore Further
1. Try Hugging Face Transformers library
2. Read "Attention Is All You Need" paper
3. Experiment with larger models
4. Build your own simple applications

### Apply Knowledge
1. Fine-tune a small model on your data
2. Build a chatbot or text completer
3. Understand modern LLM architectures (GPT-4, Claude, etc.)
4. Explore vision Transformers (ViT)

---

## Tips for Teaching

### For Workshops
1. Start with live demo (5 min)
2. Explain embeddings (10 min)
3. Deep dive into attention (20 min)
4. Explore visualizations (15 min)
5. Q&A and experimentation (10 min)

### For Self-Study
1. Read README first
2. Run with simple inputs
3. Increase complexity gradually
4. Experiment with all settings
5. Try to predict before generating

### For Technical Audiences
1. Show code alongside visualizations
2. Discuss implementation details
3. Compare with real GPT-2
4. Analyze computational complexity
5. Explore optimization opportunities

---

## Keyboard Shortcuts (Streamlit)

- `R` - Rerun the app
- `C` - Clear cache
- `Cmd/Ctrl + K` - Command palette
- `?` - Show keyboard shortcuts

---

## Support & Feedback

Found a bug? Have a suggestion? Want to contribute?

This is an educational tool meant to help people understand Transformers. Feel free to modify, extend, and share!

---

**Happy Exploring! 🎉**

Remember: The goal isn't to memorize, but to build intuition about how these powerful models work.
