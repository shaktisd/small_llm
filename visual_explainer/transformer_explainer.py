import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
import io
import time
import os
import base64

# Set page config
st.set_page_config(
    page_title="TinyGPT Visualizer",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ======================
# MODEL IMPLEMENTATION
# ======================

class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout=0.1):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.block_size = block_size
        
        self.qkv_proj = nn.Linear(n_embd, 3 * n_embd)
        self.out_proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)
        
        # Register causal mask buffer
        mask = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer("mask", mask.view(1, 1, block_size, block_size))
        
    def forward(self, x, return_attention=False):
        B, T, C = x.shape  # batch, sequence length, embedding dim
        
        # Project to Q, K, V
        qkv = self.qkv_proj(x)  # (B, T, 3*C)
        q, k, v = qkv.split(self.head_dim * self.n_head, dim=2)
        
        # Split into heads
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, n_head, T, head_dim)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        attn_scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)  # (B, n_head, T, T)
        
        # Apply causal mask (prevent looking at future tokens)
        attn_scores = attn_scores.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        
        # Softmax to get attention probabilities
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)
        
        # Apply attention to values
        out = attn_probs @ v  # (B, n_head, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, C)
        out = self.out_proj(out)
        
        if return_attention:
            return out, attn_probs
        return out

class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        return self.net(x)

class TransformerBlock(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ff = FeedForward(n_embd, dropout)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, return_attention=False):
        if return_attention:
            attn_out, attn_weights = self.attn(self.ln1(x), return_attention=True)
            x = x + self.dropout(attn_out)
            x = x + self.dropout(self.ff(self.ln2(x)))
            return x, attn_weights
        else:
            x = x + self.dropout(self.attn(self.ln1(x)))
            x = x + self.dropout(self.ff(self.ln2(x)))
            return x

class TinyGPT(nn.Module):
    def __init__(self, vocab_size, n_embd=64, n_head=2, n_layer=2, block_size=32, dropout=0.1):
        super().__init__()
        self.block_size = block_size
        self.vocab_size = vocab_size
        
        # Token and positional embeddings
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Parameter(torch.zeros(1, block_size, n_embd))
        self.dropout = nn.Dropout(dropout)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerBlock(n_embd, n_head, block_size, dropout) 
            for _ in range(n_layer)
        ])
        
        # Output layers
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, idx, return_attention=False):
        B, T = idx.shape
        assert T <= self.block_size, f"Sequence length {T} exceeds block size {self.block_size}"
        
        # Embed tokens and positions
        tok_emb = self.tok_emb(idx)  # (B, T, n_embd)
        pos_emb = self.pos_emb[:, :T, :]  # (1, T, n_embd)
        x = self.dropout(tok_emb + pos_emb)
        
        # Store attention weights if requested
        attention_weights = [] if return_attention else None
        
        # Transformer layers
        for layer in self.layers:
            if return_attention:
                x, attn_weights = layer(x, return_attention=True)
                attention_weights.append(attn_weights)
            else:
                x = layer(x)
        
        x = self.ln_f(x)
        logits = self.head(x)  # (B, T, vocab_size)
        
        if return_attention:
            return logits, attention_weights
        return logits
    
    def generate(self, idx, max_new_tokens, temperature=1.0, return_attention=False):
        """Generate tokens autoregressively with optional attention capture"""
        generated_attentions = [] if return_attention else None
        
        for _ in range(max_new_tokens):
            # Crop context to block size
            idx_cond = idx if idx.size(1) <= self.block_size else idx[:, -self.block_size:]
            
            # Get predictions
            if return_attention:
                logits, attn_weights = self(idx_cond, return_attention=True)
                if generated_attentions is not None:
                    generated_attentions.append(attn_weights)
            else:
                logits = self(idx_cond)
            
            # Focus on last token prediction
            logits = logits[:, -1, :] / temperature
            
            # Sample from distribution
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            
            # Append sampled token
            idx = torch.cat((idx, idx_next), dim=1)
        
        if return_attention:
            return idx, generated_attentions
        return idx

# ======================
# TOKENIZER & DATASET
# ======================

class CharTokenizer:
    def __init__(self, text):
        chars = sorted(list(set(text)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)
    
    def encode(self, s):
        return [self.stoi.get(c, 0) for c in s if c in self.stoi]  # 0 for unknown chars
    
    def decode(self, l):
        return ''.join([self.itos.get(i, '?') for i in l])

def get_tiny_dataset():
    """Tiny training corpus - diverse patterns for quick learning"""
    return (
        "Transformers are amazing. Attention is all you need. "
        "GPT models generate text. Deep learning revolution. "
        "AI will change the world. Code generation works well. "
        "Natural language processing. Machine learning future. "
        "Neural networks power AI. Transformers replaced RNNs."
    )

# ======================
# TRAINING FUNCTION
# ======================

@st.cache_resource
def train_model():
    """Train a tiny GPT model on minimal data - cached for performance"""
    with st.spinner("Training TinyGPT model (≈15 seconds)..."):
        # Prepare data
        text = get_tiny_dataset()
        tokenizer = CharTokenizer(text)
        data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        
        # Create training batches
        block_size = 32
        batch_size = 16
        steps = 200
        
        # Initialize model
        model = TinyGPT(
            vocab_size=tokenizer.vocab_size,
            n_embd=64,
            n_head=2,
            n_layer=2,
            block_size=block_size,
            dropout=0.0  # Minimal dropout for quick learning
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        losses = []
        
        # Training loop
        model.train()
        for step in range(steps):
            # Sample random batches
            idx = torch.randint(len(data) - block_size, (batch_size,))
            x = torch.stack([data[i:i+block_size] for i in idx])
            y = torch.stack([data[i+1:i+1+block_size] for i in idx])
            
            # Forward pass
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            losses.append(loss.item())
        
        model.eval()
        return model, tokenizer, losses, text

# ======================
# VISUALIZATION HELPERS
# ======================

def plot_attention_heatmap(attn_weights, layer_idx, head_idx, tokens, current_pos=None):
    """Create attention heatmap visualization"""
    fig, ax = plt.subplots(figsize=(6, 5))
    attn = attn_weights[0, head_idx, :, :].detach().cpu().numpy()  # First batch item
    
    # Create heatmap
    sns.heatmap(attn, ax=ax, cmap="viridis", cbar_kws={'label': 'Attention Weight'})
    
    # Annotate tokens
    ax.set_xticks(np.arange(len(tokens)) + 0.5)
    ax.set_yticks(np.arange(len(tokens)) + 0.5)
    ax.set_xticklabels(tokens, rotation=45, ha='right')
    ax.set_yticklabels(tokens)
    
    # Highlight current position if provided
    if current_pos is not None and current_pos < len(tokens):
        rect = Rectangle(
            (current_pos, 0), 1, len(tokens),
            linewidth=3, edgecolor='red', facecolor='none', linestyle='--'
        )
        ax.add_patch(rect)
        ax.text(current_pos + 0.5, len(tokens) + 0.5, 'Current Token', 
                ha='center', va='bottom', color='red', fontweight='bold')
    
    ax.set_title(f'Layer {layer_idx+1} - Head {head_idx+1}\nQuery → Keys', fontsize=12, fontweight='bold')
    plt.tight_layout()
    return fig

def plot_embedding_space(embeddings, tokens, title="Embedding Space"):
    """Visualize token embeddings using PCA"""
    from sklearn.decomposition import PCA
    
    # Reduce to 2D for visualization
    pca = PCA(n_components=2)
    emb_2d = pca.fit_transform(embeddings.detach().cpu().numpy())
    
    # Create plot
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(emb_2d[:, 0], emb_2d[:, 1], s=200, c=range(len(tokens)), cmap='tab10')
    
    # Annotate tokens
    for i, token in enumerate(tokens):
        ax.annotate(token, (emb_2d[i, 0], emb_2d[i, 1]), 
                   ha='center', va='center', fontsize=12, fontweight='bold')
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def plot_positional_encoding(pos_enc, tokens):
    """Visualize positional encoding patterns"""
    fig, ax = plt.subplots(figsize=(10, 4))
    
    # Show first 8 dimensions of positional encoding
    pos_enc_vis = pos_enc[0, :len(tokens), :8].detach().cpu().numpy().T
    
    sns.heatmap(pos_enc_vis, ax=ax, cmap="RdYlBu_r", cbar_kws={'label': 'Encoding Value'})
    
    # Annotate axes
    ax.set_xticks(np.arange(len(tokens)) + 0.5)
    ax.set_xticklabels(tokens, rotation=0)
    ax.set_yticks(np.arange(8) + 0.5)
    ax.set_yticklabels([f"Dim {i}" for i in range(8)])
    ax.set_title("Positional Encoding (First 8 Dimensions)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig

def plot_training_curve(losses):
    """Plot training loss curve"""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(losses, linewidth=2, color='#2E86AB')
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Loss")
    ax.set_title("Training Progress", fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def plot_token_probabilities(logits, tokenizer, top_k=10):
    """Visualize next token probability distribution"""
    probs = F.softmax(logits[-1, :] / 0.8, dim=-1)  # Apply mild temperature
    top_probs, top_indices = torch.topk(probs, top_k)
    
    tokens = [tokenizer.itos[i.item()] for i in top_indices]
    probabilities = top_probs.detach().cpu().numpy()
    
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(top_k), probabilities, color=plt.cm.viridis(np.linspace(0, 1, top_k)))
    
    ax.set_xticks(range(top_k))
    ax.set_xticklabels(tokens, fontsize=14, fontweight='bold')
    ax.set_ylabel("Probability", fontsize=12)
    ax.set_title("Next Token Probability Distribution", fontsize=14, fontweight='bold')
    ax.set_ylim(0, max(probabilities) * 1.2)
    
    # Add value labels on bars
    for i, (bar, prob) in enumerate(zip(bars, probabilities)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{prob:.2%}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    return fig

# ======================
# STREAMLIT APP
# ======================

def main():
    st.title("🔍 TinyGPT Visualizer: How Transformers Work")
    st.markdown("""
    **Interactive exploration of a minimal GPT model** - See how tokenization, embeddings, attention, 
    and generation work together. Type a prompt below to see the internals in action!
    """)
    
    # Load model and tokenizer (cached)
    model, tokenizer, losses, corpus = train_model()
    
    # Sidebar controls
    st.sidebar.header("🎛️ Controls")
    prompt = st.sidebar.text_input("Enter your prompt:", value="Transformers are")
    max_new_tokens = st.sidebar.slider("Max new tokens", 1, 20, 8)
    temperature = st.sidebar.slider("Temperature", 0.1, 2.0, 0.8, 0.1)
    show_attention = st.sidebar.checkbox("Show Attention Maps", value=True)
    show_embeddings = st.sidebar.checkbox("Show Embedding Space", value=True)
    
    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔤 Tokenization", 
        "🧩 Embeddings & Position", 
        "👁️ Attention Mechanism", 
        "✨ Text Generation", 
        "📈 Training Dynamics"
    ])
    
    # =============== TAB 1: TOKENIZATION ===============
    with tab1:
        st.header("🔤 Tokenization: Text → Numbers")
        st.markdown("""
        **How it works**: Characters are mapped to unique integer IDs using a vocabulary.
        This enables the model to process text as numerical data.
        """)
        
        tokens = list(prompt)
        token_ids = tokenizer.encode(prompt)
        
        # Display tokenization
        col1, col2 = st.columns([1, 2])
        with col1:
            st.subheader("Input Text")
            st.code(prompt, language=None)
        
        with col2:
            st.subheader("Tokenized Representation")
            token_df = []
            for i, (token, token_id) in enumerate(zip(tokens, token_ids)):
                token_df.append({
                    "Position": i,
                    "Character": f"`{token}`" if token != ' ' else "`␣` (space)",
                    "Token ID": token_id,
                    "Vector Size": f"{model.tok_emb.embedding_dim}D"
                })
            st.dataframe(token_df, width='stretch')
        
        st.info(f"""
        **Vocabulary size**: {tokenizer.vocab_size} unique characters  
        **Why it matters**: Tokenization enables open-vocabulary modeling - the model can handle any text 
        by breaking it into known subunits. Attention operates on these token representations.
        """)
    
    # =============== TAB 2: EMBEDDINGS & POSITION ===============
    with tab2:
        st.header("🧩 Embeddings & Positional Encoding")
        st.markdown("""
        **Key concepts**:
        - **Token Embeddings**: Each token ID maps to a dense vector in high-dimensional space
        - **Positional Encoding**: Injects token order information (critical since Transformers have no recurrence)
        """)
        
        if len(prompt) == 0:
            st.warning("Enter a prompt in the sidebar to see embeddings")
            return
        
        # Prepare input
        context = torch.tensor(tokenizer.encode(prompt), dtype=torch.long).unsqueeze(0)
        tok_emb = model.tok_emb(context)
        pos_emb = model.pos_emb[:, :context.size(1), :]
        total_emb = tok_emb + pos_emb
        
        # Embedding visualization
        if show_embeddings:
            st.subheader("Semantic Embedding Space (PCA)")
            fig_emb = plot_embedding_space(tok_emb[0], tokens, "Token Embeddings (Semantic Meaning)")
            st.pyplot(fig_emb)
            
            st.subheader("Positional Encoding Patterns")
            fig_pos = plot_positional_encoding(pos_emb, tokens)
            st.pyplot(fig_pos)
        
        # Embedding matrix view
        st.subheader("Embedding Matrix (First 16 Dimensions)")
        emb_vis = tok_emb[0, :, :16].detach().cpu().numpy()
        fig, ax = plt.subplots(figsize=(10, max(4, len(tokens) * 0.6)))
        sns.heatmap(emb_vis, ax=ax, cmap="coolwarm", center=0, 
                    xticklabels=[f"Dim {i}" for i in range(16)],
                    yticklabels=tokens, cbar_kws={'label': 'Activation Value'})
        ax.set_title("Token Embedding Matrix", fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        
        st.info("""
        **Why it matters**: Embeddings transform discrete tokens into continuous vectors where similar 
        concepts have similar representations. Positional encoding allows the model to understand word order 
        - critical for language understanding. Without it, "cat chases dog" and "dog chases cat" would be identical!
        """)
    
    # =============== TAB 3: ATTENTION ===============
    with tab3:
        st.header("👁️ Attention Mechanism: The Core Innovation")
        st.markdown("""
        **How attention works**:
        - **Query**: "What should I pay attention to?"
        - **Key**: "What do I contain that might be relevant?"
        - **Value**: "What information should I contribute?"
        
        **Masked attention** (used in GPT) prevents looking at future tokens during training/generation.
        """)
        
        if len(prompt) == 0:
            st.warning("Enter a prompt in the sidebar to see attention maps")
            return
        
        # Get attention weights
        with torch.no_grad():
            _, attn_weights = model(context, return_attention=True)
        
        # Show attention for each layer and head
        for layer_idx, layer_attn in enumerate(attn_weights):
            st.subheader(f"Layer {layer_idx+1} Attention Heads")
            cols = st.columns(model.layers[0].attn.n_head)
            
            for head_idx in range(model.layers[0].attn.n_head):
                with cols[head_idx]:
                    fig = plot_attention_heatmap(
                        layer_attn, 
                        layer_idx, 
                        head_idx, 
                        tokens,
                        current_pos=len(tokens)-1  # Highlight last token
                    )
                    st.pyplot(fig)
        
        st.info("""
        **Why it matters**: Attention allows the model to dynamically focus on relevant parts of the context. 
        Different heads learn specialized functions:
        - Head 1 might focus on syntactic relationships (subject-verb agreement)
        - Head 2 might track long-range dependencies (pronoun resolution)
        
        The causal mask (lower triangle) ensures autoregressive generation - the model only sees past tokens.
        """)
    
    # =============== TAB 4: GENERATION ===============
    with tab4:
        st.header("✨ Text Generation: Step-by-Step")
        st.markdown("""
        Watch how TinyGPT generates text token-by-token, with attention maps updating at each step.
        The model only sees previous tokens (causal attention) and predicts the next most probable token.
        """)
        
        if len(prompt) == 0:
            st.warning("Enter a prompt in the sidebar to start generation")
            return
        
        # Generation button
        if st.button("▶️ Generate Text", type="primary"):
            with torch.no_grad():
                # Initialize context
                context = torch.tensor(tokenizer.encode(prompt), dtype=torch.long).unsqueeze(0)
                full_context = context.clone()
                
                # Generation loop with visualization
                for step in range(max_new_tokens):
                    # Get predictions and attention
                    logits, attn_weights = model(full_context, return_attention=True)
                    
                    # Sample next token
                    next_token_logits = logits[:, -1, :] / temperature
                    probs = F.softmax(next_token_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                    
                    # Decode next token
                    next_char = tokenizer.decode([next_token.item()])
                    
                    # Display current state
                    st.subheader(f"Step {step+1}: Generating '{next_char}'")
                    
                    # Show current context
                    current_text = tokenizer.decode(full_context[0].tolist())
                    st.code(current_text + "▌", language=None)  # Cursor indicator
                    
                    # Show attention for last layer/head
                    if show_attention and step < 5:  # Limit for performance
                        st.markdown("**Latest Attention (Layer 2, Head 1):**")
                        tokens_vis = list(current_text)
                        fig = plot_attention_heatmap(
                            attn_weights[-1], 
                            len(attn_weights)-1, 
                            0, 
                            tokens_vis,
                            current_pos=len(tokens_vis)-1
                        )
                        st.pyplot(fig)
                    
                    # Show probability distribution for next token
                    if step == 0 or step == max_new_tokens - 1:
                        st.markdown("**Next Token Probabilities:**")
                        fig_probs = plot_token_probabilities(logits[0], tokenizer, top_k=8)
                        st.pyplot(fig_probs)
                    
                    # Update context
                    full_context = torch.cat([full_context, next_token], dim=1)
                    
                    # Small delay for visualization effect
                    time.sleep(0.3)
                
                # Final output
                final_text = tokenizer.decode(full_context[0].tolist())
                st.success(f"**Generated Text:**\n\n{final_text}")
        
        st.info("""
        **Autoregressive generation**: At each step, the model:
        1. Processes all previous tokens through the Transformer stack
        2. Computes attention over the context (masked to prevent future peeking)
        3. Predicts a probability distribution over the vocabulary
        4. Samples the next token (influenced by temperature)
        5. Appends the token and repeats
        
        **Temperature effect**: 
        - Low (0.1-0.5): Conservative, high-probability tokens
        - Medium (0.7-1.0): Balanced creativity
        - High (1.5+): Diverse but potentially incoherent output
        """)
    
    # =============== TAB 5: TRAINING DYNAMICS ===============
    with tab5:
        st.header("📈 Training Dynamics: How Learning Happens")
        st.markdown("""
        Watch how the model learns patterns from text through gradient descent. 
        The loss curve shows how prediction error decreases as the model internalizes language patterns.
        """)
        
        # Training curve
        st.subheader("Training Loss Curve")
        fig_loss = plot_training_curve(losses)
        st.pyplot(fig_loss)
        
        # Training corpus preview
        st.subheader("Training Corpus (First 200 chars)")
        st.code(corpus[:200] + "...", language=None)
        
        # Model architecture summary
        st.subheader("Model Architecture")
        arch_cols = st.columns(3)
        with arch_cols[0]:
            st.metric("Parameters", f"{sum(p.numel() for p in model.parameters()):,}")
        with arch_cols[1]:
            st.metric("Layers", model.layers.__len__())
        with arch_cols[2]:
            st.metric("Heads", model.layers[0].attn.n_head)
        
        st.info("""
        **Training objective**: Minimize cross-entropy loss for next-token prediction:
        `L = -log P(xₜ | x₁, ..., xₜ₋₁)`
        
        **Why it works**: By predicting the next token in massive text corpora, the model learns:
        - Grammar and syntax patterns
        - World knowledge and facts
        - Reasoning capabilities (emergent at scale)
        - Code and mathematical patterns
        
        **Key innovation**: Unlike RNNs, Transformers process all tokens in parallel during training 
        (thanks to causal masking), enabling massive speedups on modern hardware.
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    **TinyGPT Visualizer** • Based on "Attention Is All You Need" (Vaswani et al. 2017)  
    This minimal implementation demonstrates core Transformer concepts with a 2-layer, 2-head model. 
    Real GPT models scale these principles to billions of parameters.
    """)

if __name__ == "__main__":
    main()