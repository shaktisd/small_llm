"""
Transformer Explainer - Interactive GPT-2 Visualization
=======================================================
This application demonstrates how Transformer models (like GPT-2) generate text
step-by-step, showing the internal workings of embeddings, attention, and MLPs.
"""

import streamlit as st
import numpy as np
import torch
import torch.nn.functional as F
from typing import List, Tuple, Dict
import json
import plotly.graph_objects as go
import plotly.express as px
from dataclasses import dataclass

# Set page config
st.set_page_config(
    page_title="Transformer Explainer",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better visualization
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #4A90E2;
        margin-bottom: 1rem;
    }
    .section-header {
        font-size: 1.8rem;
        font-weight: bold;
        color: #2E86AB;
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #4A90E2;
        padding-bottom: 0.5rem;
    }
    .step-box {
        background-color: #f0f8ff;
        border-left: 4px solid #4A90E2;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 4px;
    }
    .metric-box {
        background-color: #fff;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


@dataclass
class TransformerConfig:
    """Configuration for GPT-2 Small model"""
    vocab_size: int = 50257
    n_embd: int = 768
    n_head: int = 12
    n_layer: int = 12
    max_seq_len: int = 1024
    dropout: float = 0.1
    
    
class SimpleTokenizer:
    """Simple character-level tokenizer for demonstration"""
    
    def __init__(self):
        # Create a simple vocabulary
        self.vocab = {
            '<PAD>': 0, '<UNK>': 1, '<BOS>': 2, '<EOS>': 3,
        }
        # Add common characters
        chars = " abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?;:-'\""
        for i, char in enumerate(chars, start=4):
            self.vocab[char] = i
        
        self.id_to_token = {v: k for k, v in self.vocab.items()}
        self.vocab_size = len(self.vocab)
    
    def encode(self, text: str) -> List[int]:
        """Convert text to token IDs"""
        return [self.vocab.get(char, self.vocab['<UNK>']) for char in text]
    
    def decode(self, token_ids: List[int]) -> str:
        """Convert token IDs back to text"""
        return ''.join([self.id_to_token.get(tid, '<UNK>') for tid in token_ids])


class AttentionHead:
    """Single attention head implementation"""
    
    def __init__(self, config: TransformerConfig, head_idx: int):
        self.config = config
        self.head_idx = head_idx
        self.head_dim = config.n_embd // config.n_head
        
        # Initialize random weights for Q, K, V projections
        self.W_q = np.random.randn(config.n_embd, self.head_dim) * 0.02
        self.W_k = np.random.randn(config.n_embd, self.head_dim) * 0.02
        self.W_v = np.random.randn(config.n_embd, self.head_dim) * 0.02
    
    def forward(self, x: np.ndarray, mask: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform attention for a single head
        
        Args:
            x: Input embeddings [seq_len, n_embd]
            mask: Attention mask [seq_len, seq_len]
        
        Returns:
            output: Attention output [seq_len, head_dim]
            attention_weights: Attention scores [seq_len, seq_len]
        """
        # Project to Q, K, V
        Q = x @ self.W_q  # [seq_len, head_dim]
        K = x @ self.W_k  # [seq_len, head_dim]
        V = x @ self.W_v  # [seq_len, head_dim]
        
        # Compute attention scores (Q @ K^T) / sqrt(d_k)
        scores = (Q @ K.T) / np.sqrt(self.head_dim)  # [seq_len, seq_len]
        
        # Apply causal mask (prevent looking at future tokens)
        if mask is not None:
            scores = scores + mask
        
        # Apply softmax to get attention weights
        attention_weights = self._softmax(scores, axis=-1)
        
        # Weighted sum of values
        output = attention_weights @ V  # [seq_len, head_dim]
        
        return output, attention_weights
    
    @staticmethod
    def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
        """Numerically stable softmax"""
        x_max = np.max(x, axis=axis, keepdims=True)
        exp_x = np.exp(x - x_max)
        return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


class MultiHeadAttention:
    """Multi-head self-attention mechanism"""
    
    def __init__(self, config: TransformerConfig):
        self.config = config
        self.heads = [AttentionHead(config, i) for i in range(config.n_head)]
        
        # Output projection
        self.W_o = np.random.randn(config.n_embd, config.n_embd) * 0.02
    
    def forward(self, x: np.ndarray, return_attention: bool = True):
        """
        Multi-head attention forward pass
        
        Args:
            x: Input embeddings [seq_len, n_embd]
            return_attention: Whether to return attention weights
        
        Returns:
            output: Attention output [seq_len, n_embd]
            all_attention_weights: List of attention weights for each head
        """
        seq_len = x.shape[0]
        
        # Create causal mask
        mask = np.triu(np.ones((seq_len, seq_len)) * -1e9, k=1)
        
        # Run each attention head
        head_outputs = []
        all_attention_weights = []
        
        for head in self.heads:
            output, attention = head.forward(x, mask)
            head_outputs.append(output)
            all_attention_weights.append(attention)
        
        # Concatenate all heads
        concat_output = np.concatenate(head_outputs, axis=-1)  # [seq_len, n_embd]
        
        # Final linear projection
        output = concat_output @ self.W_o
        
        if return_attention:
            return output, all_attention_weights
        return output


class MLP:
    """Feed-forward network with GELU activation"""
    
    def __init__(self, config: TransformerConfig):
        self.config = config
        hidden_dim = 4 * config.n_embd  # GPT-2 uses 4x expansion
        
        # Two linear layers
        self.W1 = np.random.randn(config.n_embd, hidden_dim) * 0.02
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, config.n_embd) * 0.02
        self.b2 = np.zeros(config.n_embd)
    
    def gelu(self, x: np.ndarray) -> np.ndarray:
        """
        GELU activation function
        GELU(x) = x * Φ(x) where Φ is the cumulative distribution function
        Approximation: 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
        """
        return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        MLP forward pass
        
        Args:
            x: Input [seq_len, n_embd]
        
        Returns:
            output: [seq_len, n_embd]
        """
        # First linear layer
        hidden = x @ self.W1 + self.b1
        
        # GELU activation
        hidden = self.gelu(hidden)
        
        # Second linear layer
        output = hidden @ self.W2 + self.b2
        
        return output


class LayerNorm:
    """Layer Normalization"""
    
    def __init__(self, n_embd: int, eps: float = 1e-5):
        self.eps = eps
        self.gamma = np.ones(n_embd)
        self.beta = np.zeros(n_embd)
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Normalize across the embedding dimension
        
        Args:
            x: Input [seq_len, n_embd]
        
        Returns:
            normalized: [seq_len, n_embd]
        """
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        
        normalized = (x - mean) / np.sqrt(var + self.eps)
        
        return self.gamma * normalized + self.beta


class TransformerBlock:
    """Single Transformer block with attention and MLP"""
    
    def __init__(self, config: TransformerConfig):
        self.config = config
        self.attention = MultiHeadAttention(config)
        self.mlp = MLP(config)
        self.ln1 = LayerNorm(config.n_embd)
        self.ln2 = LayerNorm(config.n_embd)
    
    def forward(self, x: np.ndarray, return_attention: bool = True):
        """
        Transformer block forward pass
        
        Args:
            x: Input embeddings [seq_len, n_embd]
            return_attention: Whether to return attention weights
        
        Returns:
            output: Block output [seq_len, n_embd]
            attention_weights: Attention weights from all heads
        """
        # Self-attention with residual connection
        normed_x = self.ln1.forward(x)
        
        if return_attention:
            attn_output, attention_weights = self.attention.forward(normed_x, return_attention=True)
        else:
            attn_output = self.attention.forward(normed_x, return_attention=False)
            attention_weights = None
        
        x = x + attn_output  # Residual connection
        
        # MLP with residual connection
        normed_x = self.ln2.forward(x)
        mlp_output = self.mlp.forward(normed_x)
        x = x + mlp_output  # Residual connection
        
        return x, attention_weights


class GPT2Model:
    """Simplified GPT-2 model for educational purposes"""
    
    def __init__(self, config: TransformerConfig):
        self.config = config
        
        # Token embeddings
        self.token_embedding = np.random.randn(config.vocab_size, config.n_embd) * 0.02
        
        # Positional embeddings
        self.position_embedding = np.random.randn(config.max_seq_len, config.n_embd) * 0.02
        
        # Transformer blocks
        self.blocks = [TransformerBlock(config) for _ in range(config.n_layer)]
        
        # Final layer norm
        self.ln_f = LayerNorm(config.n_embd)
        
        # Output projection (language modeling head)
        self.lm_head = np.random.randn(config.n_embd, config.vocab_size) * 0.02
    
    def forward(self, token_ids: List[int], return_all_states: bool = True):
        """
        Full forward pass through the model
        
        Args:
            token_ids: List of token IDs
            return_all_states: Whether to return intermediate states
        
        Returns:
            logits: Output logits [seq_len, vocab_size]
            states: Dictionary containing intermediate activations
        """
        seq_len = len(token_ids)
        
        # Step 1: Token Embedding
        token_embeds = self.token_embedding[token_ids]  # [seq_len, n_embd]
        
        # Step 2: Positional Embedding
        position_ids = np.arange(seq_len)
        position_embeds = self.position_embedding[position_ids]  # [seq_len, n_embd]
        
        # Combine embeddings
        x = token_embeds + position_embeds
        
        # Store intermediate states
        states = {
            'token_embeddings': token_embeds,
            'position_embeddings': position_embeds,
            'input_embeddings': x,
            'block_outputs': [],
            'attention_weights': []
        }
        
        # Step 3: Pass through Transformer blocks
        for i, block in enumerate(self.blocks):
            x, attention = block.forward(x, return_attention=True)
            
            if return_all_states:
                states['block_outputs'].append(x.copy())
                states['attention_weights'].append(attention)
        
        # Step 4: Final layer norm
        x = self.ln_f.forward(x)
        states['final_hidden'] = x
        
        # Step 5: Language modeling head
        logits = x @ self.lm_head  # [seq_len, vocab_size]
        
        return logits, states
    
    def generate_next_token(self, token_ids: List[int], temperature: float = 1.0, 
                          top_k: int = 50, top_p: float = 0.9) -> Tuple[int, np.ndarray]:
        """
        Generate the next token given current sequence
        
        Args:
            token_ids: Current sequence of token IDs
            temperature: Temperature for sampling (higher = more random)
            top_k: Keep only top k tokens
            top_p: Keep tokens with cumulative probability >= top_p
        
        Returns:
            next_token: Sampled token ID
            probabilities: Full probability distribution
        """
        logits, _ = self.forward(token_ids, return_all_states=False)
        
        # Get logits for the last token
        last_logits = logits[-1]  # [vocab_size]
        
        # Apply temperature
        last_logits = last_logits / temperature
        
        # Apply top-k filtering
        if top_k > 0:
            indices_to_remove = last_logits < np.partition(last_logits, -top_k)[-top_k]
            last_logits[indices_to_remove] = -np.inf
        
        # Convert to probabilities
        probabilities = np.exp(last_logits - np.max(last_logits))
        probabilities = probabilities / np.sum(probabilities)
        
        # Apply top-p (nucleus) filtering
        if top_p < 1.0:
            sorted_indices = np.argsort(probabilities)[::-1]
            sorted_probs = probabilities[sorted_indices]
            cumulative_probs = np.cumsum(sorted_probs)
            
            # Remove tokens with cumulative probability above top_p
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[0] = False  # Keep at least one token
            
            indices_to_remove = sorted_indices[sorted_indices_to_remove]
            probabilities[indices_to_remove] = 0
            probabilities = probabilities / np.sum(probabilities)
        
        # Sample from the distribution
        next_token = np.random.choice(len(probabilities), p=probabilities)
        
        return next_token, probabilities


# =============================================================================
# Visualization Functions
# =============================================================================

def visualize_embeddings(token_embeds: np.ndarray, position_embeds: np.ndarray, 
                        combined_embeds: np.ndarray, tokens: List[str]):
    """Visualize token and positional embeddings"""
    
    st.markdown('<div class="section-header">📊 Step 1: Embeddings</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="step-box">
    <h4>How Embeddings Work:</h4>
    <p><b>Tokenization:</b> Text is broken into small units (tokens). Each token gets a unique ID.</p>
    <p><b>Token Embedding:</b> Each token ID is mapped to a 768-dimensional vector through a learned lookup table.</p>
    <p><b>Positional Encoding:</b> Position information is added by summing learned positional embeddings.</p>
    <p>The result is a rich representation that captures both the meaning (from token) and position (from positional encoding).</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Token Embeddings")
        st.write(f"Shape: {token_embeds.shape}")
        
        # Show heatmap of first few dimensions
        fig = go.Figure(data=go.Heatmap(
            z=token_embeds[:, :50].T,
            x=tokens,
            y=[f"Dim {i}" for i in range(50)],
            colorscale='Viridis'
        ))
        fig.update_layout(
            title="Token Embedding Values (first 50 dimensions)",
            height=300,
            xaxis_title="Tokens",
            yaxis_title="Embedding Dimensions"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Positional Embeddings")
        st.write(f"Shape: {position_embeds.shape}")
        
        fig = go.Figure(data=go.Heatmap(
            z=position_embeds[:, :50].T,
            x=list(range(len(tokens))),
            y=[f"Dim {i}" for i in range(50)],
            colorscale='Plasma'
        ))
        fig.update_layout(
            title="Positional Embedding Values (first 50 dimensions)",
            height=300,
            xaxis_title="Position",
            yaxis_title="Embedding Dimensions"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Combined embeddings
    st.subheader("Combined Embeddings (Token + Position)")
    fig = go.Figure(data=go.Heatmap(
        z=combined_embeds[:, :50].T,
        x=tokens,
        y=[f"Dim {i}" for i in range(50)],
        colorscale='RdBu',
        zmid=0
    ))
    fig.update_layout(
        title="Final Input Embeddings (first 50 dimensions)",
        height=350,
        xaxis_title="Tokens",
        yaxis_title="Embedding Dimensions"
    )
    st.plotly_chart(fig, use_container_width=True)


def visualize_attention(attention_weights: List[np.ndarray], tokens: List[str], 
                       block_idx: int, head_idx: int):
    """Visualize attention patterns for a specific head"""
    
    attention = attention_weights[block_idx][head_idx]
    
    st.markdown(f"""
    <div class="step-box">
    <h4>Multi-Head Self-Attention (Block {block_idx + 1}, Head {head_idx + 1}):</h4>
    <p><b>Query-Key Matching:</b> Each token's Query vector is compared with all Key vectors using dot product.</p>
    <p><b>Causal Masking:</b> Future tokens are masked (set to -∞) so the model can't "peek ahead".</p>
    <p><b>Softmax:</b> Attention scores are converted to probabilities that sum to 1.</p>
    <p><b>Value Weighting:</b> These probabilities weight the Value vectors to produce the output.</p>
    <p>Brighter cells show which tokens this position is "attending to" most strongly.</p>
    </div>
    """, unsafe_allow_html=True)
    
    fig = go.Figure(data=go.Heatmap(
        z=attention,
        x=tokens,
        y=tokens,
        colorscale='Blues',
        text=np.round(attention, 3),
        texttemplate='%{text}',
        textfont={"size": 10},
        hovertemplate='From: %{y}<br>To: %{x}<br>Attention: %{z:.3f}<extra></extra>'
    ))
    
    fig.update_layout(
        title=f"Attention Pattern - Block {block_idx + 1}, Head {head_idx + 1}",
        xaxis_title="Attending TO (Keys)",
        yaxis_title="Attending FROM (Queries)",
        height=400,
        width=600
    )
    
    st.plotly_chart(fig, use_container_width=True)


def visualize_all_heads(attention_weights: List[np.ndarray], tokens: List[str], block_idx: int):
    """Visualize all attention heads in a block"""
    
    st.markdown(f'<div class="section-header">🎯 Multi-Head Attention - Block {block_idx + 1}</div>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    <div class="step-box">
    <h4>Why Multiple Heads?</h4>
    <p>Different attention heads learn to focus on different patterns:</p>
    <ul>
        <li><b>Syntax Head:</b> Might focus on grammatical relationships (subject-verb agreement)</li>
        <li><b>Semantic Head:</b> Might capture meaning and context</li>
        <li><b>Positional Head:</b> Might track distance between related words</li>
        <li><b>Copying Head:</b> Might help with copying or repeating patterns</li>
    </ul>
    <p>Each head operates independently, then their outputs are concatenated and projected.</p>
    </div>
    """, unsafe_allow_html=True)
    
    n_heads = len(attention_weights[block_idx])
    cols_per_row = 4
    n_rows = (n_heads + cols_per_row - 1) // cols_per_row
    
    for row in range(n_rows):
        cols = st.columns(cols_per_row)
        for col_idx in range(cols_per_row):
            head_idx = row * cols_per_row + col_idx
            if head_idx < n_heads:
                with cols[col_idx]:
                    attention = attention_weights[block_idx][head_idx]
                    
                    fig = go.Figure(data=go.Heatmap(
                        z=attention,
                        colorscale='Blues',
                        showscale=False
                    ))
                    
                    fig.update_layout(
                        title=f"Head {head_idx + 1}",
                        height=200,
                        margin=dict(l=20, r=20, t=40, b=20),
                        xaxis=dict(showticklabels=False),
                        yaxis=dict(showticklabels=False)
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)


def visualize_mlp_activation(mlp_input: np.ndarray, mlp_output: np.ndarray, tokens: List[str]):
    """Visualize MLP transformation"""
    
    st.markdown('<div class="section-header">🔧 MLP (Feed-Forward Network)</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="step-box">
    <h4>How MLP Works:</h4>
    <p><b>Expansion:</b> First linear layer expands from 768 to 3072 dimensions (4x).</p>
    <p><b>GELU Activation:</b> Non-linear function that allows small values to pass partially and large values fully.</p>
    <p><b>Compression:</b> Second linear layer compresses back to 768 dimensions.</p>
    <p><b>Purpose:</b> Refines each token's representation independently, adding expressiveness beyond attention.</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("MLP Input (after attention)")
        fig = go.Figure(data=go.Heatmap(
            z=mlp_input[:, :50].T,
            x=tokens,
            y=[f"Dim {i}" for i in range(50)],
            colorscale='Viridis'
        ))
        fig.update_layout(height=300, title="Input to MLP")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("MLP Output (refined representation)")
        fig = go.Figure(data=go.Heatmap(
            z=mlp_output[:, :50].T,
            x=tokens,
            y=[f"Dim {i}" for i in range(50)],
            colorscale='Viridis'
        ))
        fig.update_layout(height=300, title="Output from MLP")
        st.plotly_chart(fig, use_container_width=True)
    
    # Show the difference
    st.subheader("MLP Transformation (Output - Input)")
    difference = mlp_output - mlp_input
    fig = go.Figure(data=go.Heatmap(
        z=difference[:, :50].T,
        x=tokens,
        y=[f"Dim {i}" for i in range(50)],
        colorscale='RdBu',
        zmid=0
    ))
    fig.update_layout(
        height=300,
        title="Changes Made by MLP (showing refinement)"
    )
    st.plotly_chart(fig, use_container_width=True)


def visualize_probabilities(probabilities: np.ndarray, tokenizer: SimpleTokenizer, top_k: int = 20):
    """Visualize output probabilities"""
    
    st.markdown('<div class="section-header">📈 Step 5: Probabilities & Next Token Selection</div>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    <div class="step-box">
    <h4>From Logits to Probabilities:</h4>
    <p><b>Logits:</b> Raw scores from the final layer (can be any value).</p>
    <p><b>Softmax:</b> Converts logits to probabilities between 0 and 1 that sum to 1.</p>
    <p><b>Temperature:</b> Controls randomness. Low = more predictable, High = more creative.</p>
    <p><b>Sampling Strategies:</b></p>
    <ul>
        <li><b>Greedy:</b> Always pick the highest probability token</li>
        <li><b>Top-k:</b> Sample from the k most likely tokens</li>
        <li><b>Top-p (nucleus):</b> Sample from smallest set with cumulative probability ≥ p</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Get top k tokens
    top_indices = np.argsort(probabilities)[-top_k:][::-1]
    top_probs = probabilities[top_indices]
    top_tokens = [tokenizer.id_to_token.get(idx, '<UNK>') for idx in top_indices]
    
    # Create bar chart
    fig = go.Figure(data=[
        go.Bar(
            x=top_tokens,
            y=top_probs,
            text=[f"{p:.4f}" for p in top_probs],
            textposition='auto',
            marker_color='lightblue'
        )
    ])
    
    fig.update_layout(
        title=f"Top {top_k} Most Probable Next Tokens",
        xaxis_title="Token",
        yaxis_title="Probability",
        height=400,
        yaxis=dict(range=[0, max(top_probs) * 1.1])
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Show probability distribution
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Most Likely Token", f"'{top_tokens[0]}'", f"{top_probs[0]:.2%}")
    with col2:
        st.metric("Second Most Likely", f"'{top_tokens[1]}'", f"{top_probs[1]:.2%}")
    with col3:
        st.metric("Third Most Likely", f"'{top_tokens[2]}'", f"{top_probs[2]:.2%}")


def visualize_residual_connections(block_outputs: List[np.ndarray], tokens: List[str]):
    """Visualize how information flows through residual connections"""
    
    st.markdown('<div class="section-header">🔄 Residual Connections Across Blocks</div>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    <div class="step-box">
    <h4>Why Residual Connections?</h4>
    <p>Residual connections (skip connections) add the input to the output: <code>output = input + transformation(input)</code></p>
    <p><b>Benefits:</b></p>
    <ul>
        <li>Prevents information loss through deep networks</li>
        <li>Enables training of very deep models (12 layers in GPT-2 small)</li>
        <li>Creates gradient highways for better learning</li>
        <li>Each block can make small refinements rather than complete transformations</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Show evolution across blocks
    n_blocks_to_show = min(6, len(block_outputs))
    fig = go.Figure()
    
    # Pick a few dimensions to track
    dims_to_track = [0, 100, 200, 300, 400, 500]
    
    for dim in dims_to_track:
        values_across_blocks = [block_outputs[i][-1, dim] for i in range(n_blocks_to_show)]
        fig.add_trace(go.Scatter(
            x=list(range(1, n_blocks_to_show + 1)),
            y=values_across_blocks,
            mode='lines+markers',
            name=f'Dimension {dim}',
            line=dict(width=2)
        ))
    
    fig.update_layout(
        title="Evolution of Selected Embedding Dimensions Across Transformer Blocks",
        xaxis_title="Block Number",
        yaxis_title="Value",
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# Main Application
# =============================================================================

def main():
    st.markdown('<div class="main-header">🤖 Transformer Explainer</div>', unsafe_allow_html=True)
    
    st.markdown("""
    This interactive tool demonstrates how **Transformer models** (like GPT-2) generate text step-by-step.
    Transformers power modern AI systems like ChatGPT, Claude, and Gemini.
    
    **How it works:** The model predicts the next token by processing your input through multiple layers:
    1. **Embeddings** - Convert text to numbers
    2. **Transformer Blocks** - Mix information (attention) and refine it (MLP)
    3. **Probabilities** - Determine the most likely next token
    """)
    
    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")
    
    # Model configuration
    st.sidebar.subheader("Model Settings")
    n_layers = st.sidebar.slider("Number of Transformer Blocks", 1, 12, 4, 
                                 help="GPT-2 small uses 12 blocks")
    n_heads = st.sidebar.slider("Number of Attention Heads", 1, 12, 4,
                                help="GPT-2 small uses 12 heads")
    
    # Generation settings
    st.sidebar.subheader("Generation Settings")
    temperature = st.sidebar.slider("Temperature", 0.1, 2.0, 0.8, 0.1,
                                    help="Higher = more random, Lower = more predictable")
    top_k = st.sidebar.slider("Top-k", 0, 100, 50,
                              help="Sample from top k tokens (0 = disabled)")
    top_p = st.sidebar.slider("Top-p (Nucleus)", 0.0, 1.0, 0.9, 0.05,
                              help="Sample from tokens with cumulative prob ≥ p")
    
    # Visualization settings
    st.sidebar.subheader("Visualization")
    show_all_heads = st.sidebar.checkbox("Show All Attention Heads", value=False)
    show_residual = st.sidebar.checkbox("Show Residual Connections", value=True)
    
    # Input text
    st.markdown("---")
    st.subheader("📝 Input Text")
    
    example_texts = [
        "The cat sat on the",
        "Once upon a time",
        "In the beginning",
        "The quick brown fox",
        "Hello world"
    ]
    
    col1, col2 = st.columns([3, 1])
    with col1:
        input_text = st.text_input("Enter your text:", value="The cat sat on the",
                                   help="Enter text and see how the model processes it")
    with col2:
        st.write("")
        st.write("")
        if st.button("🎲 Random Example"):
            input_text = np.random.choice(example_texts)
    
    if not input_text:
        st.warning("Please enter some text to begin!")
        return
    
    # Initialize tokenizer and model
    with st.spinner("Initializing model..."):
        tokenizer = SimpleTokenizer()
        
        config = TransformerConfig(
            vocab_size=tokenizer.vocab_size,
            n_layer=n_layers,
            n_head=n_heads
        )
        
        model = GPT2Model(config)
    
    # Tokenize input
    token_ids = tokenizer.encode(input_text)
    tokens = [tokenizer.id_to_token[tid] for tid in token_ids]
    
    st.info(f"**Tokenized Input:** {tokens} → IDs: {token_ids}")
    
    # Forward pass
    with st.spinner("Running forward pass through Transformer..."):
        logits, states = model.forward(token_ids, return_all_states=True)
    
    # Visualize embeddings
    visualize_embeddings(
        states['token_embeddings'],
        states['position_embeddings'],
        states['input_embeddings'],
        tokens
    )
    
    # Visualize transformer blocks
    st.markdown("---")
    st.markdown('<div class="section-header">🏗️ Transformer Blocks</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="step-box">
    <h4>What Happens in Each Block?</h4>
    <ol>
        <li><b>Layer Normalization:</b> Stabilize the inputs</li>
        <li><b>Multi-Head Self-Attention:</b> Let tokens share information</li>
        <li><b>Residual Connection:</b> Add input to attention output</li>
        <li><b>Layer Normalization:</b> Stabilize again</li>
        <li><b>MLP:</b> Refine each token independently</li>
        <li><b>Residual Connection:</b> Add to MLP output</li>
    </ol>
    <p>This structure repeats for all 12 blocks in GPT-2 small.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Select block to visualize
    block_to_show = st.selectbox("Select Block to Visualize", 
                                 range(1, n_layers + 1),
                                 format_func=lambda x: f"Block {x}")
    block_idx = block_to_show - 1
    
    # Show attention patterns
    if show_all_heads:
        visualize_all_heads(states['attention_weights'], tokens, block_idx)
    else:
        head_to_show = st.slider("Select Attention Head", 1, n_heads, 1)
        visualize_attention(states['attention_weights'], tokens, block_idx, head_to_show - 1)
    
    # Visualize MLP (we'll use the difference between block inputs and outputs)
    if block_idx < len(states['block_outputs']):
        if block_idx == 0:
            mlp_input = states['input_embeddings']
        else:
            mlp_input = states['block_outputs'][block_idx - 1]
        
        mlp_output = states['block_outputs'][block_idx]
        visualize_mlp_activation(mlp_input, mlp_output, tokens)
    
    # Visualize residual connections
    if show_residual and len(states['block_outputs']) > 1:
        visualize_residual_connections(states['block_outputs'], tokens)
    
    # Generate next token
    st.markdown("---")
    st.markdown('<div class="section-header">🎯 Next Token Generation</div>', unsafe_allow_html=True)
    
    with st.spinner("Generating next token..."):
        next_token_id, probabilities = model.generate_next_token(
            token_ids,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p
        )
        next_token = tokenizer.id_to_token[next_token_id]
    
    # Visualize probabilities
    visualize_probabilities(probabilities, tokenizer, top_k=20)
    
    # Show result
    st.markdown("---")
    st.success(f"**Generated Next Token:** '{next_token}'")
    st.info(f"**Complete Sequence:** {input_text}{next_token}")
    
    # Additional explanations
    with st.expander("📚 Learn More About Key Concepts"):
        st.markdown("""
        ### Key Transformer Concepts
        
        #### 1. Self-Attention
        - Allows each token to "look at" all previous tokens
        - Creates context-aware representations
        - Uses Query-Key-Value mechanism
        
        #### 2. Multi-Head Attention
        - Runs multiple attention mechanisms in parallel
        - Each head can focus on different patterns
        - Outputs are concatenated and projected
        
        #### 3. Positional Encoding
        - Gives the model information about token order
        - GPT-2 uses learned positional embeddings
        - Other models use sinusoidal or rotary encodings (RoPE)
        
        #### 4. Layer Normalization
        - Stabilizes training and inference
        - Normalizes across the embedding dimension
        - Applied before attention and MLP
        
        #### 5. Residual Connections
        - Add input directly to output
        - Prevent information loss in deep networks
        - Enable training of very deep models
        
        #### 6. GELU Activation
        - Smooth approximation of ReLU
        - Allows small values to pass partially
        - Used in GPT-2's MLP layers
        
        #### 7. Causal Masking
        - Prevents looking at future tokens
        - Essential for autoregressive generation
        - Implemented as upper triangular mask
        
        #### 8. Temperature Sampling
        - Controls randomness in generation
        - Low temperature (0.2): More predictable
        - High temperature (1.5): More creative
        
        #### 9. Top-k and Top-p Sampling
        - Top-k: Keep only k most likely tokens
        - Top-p: Keep tokens with cumulative probability ≥ p
        - Balance between quality and diversity
        """)
    
    with st.expander("🔍 Technical Details"):
        st.markdown(f"""
        ### Model Architecture
        
        - **Model:** Simplified GPT-2 Small
        - **Vocabulary Size:** {config.vocab_size:,}
        - **Embedding Dimension:** {config.n_embd}
        - **Number of Layers:** {config.n_layer}
        - **Number of Heads:** {config.n_head}
        - **Head Dimension:** {config.n_embd // config.n_head}
        - **MLP Hidden Dimension:** {4 * config.n_embd}
        - **Max Sequence Length:** {config.max_seq_len}
        
        ### Current Generation Settings
        
        - **Temperature:** {temperature}
        - **Top-k:** {top_k}
        - **Top-p:** {top_p}
        
        ### Input Statistics
        
        - **Input Length:** {len(token_ids)} tokens
        - **Token IDs:** {token_ids}
        - **Tokens:** {tokens}
        """)


if __name__ == "__main__":
    main()
