"""
Serial vs Parallel Matrix Multiplication Performance Demo
A Streamlit app demonstrating true parallel execution with multiprocessing
"""

import streamlit as st
import time
import pandas as pd
import plotly.graph_objects as go
import numpy as np
import platform

# Import multiprocessing with platform-specific handling
import multiprocessing as mp
from multiprocessing import Pool, cpu_count

# Fix multiprocessing on macOS
if platform.system() == 'Darwin':
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        # Start method already set, ignore
        pass

# Set page config
st.set_page_config(
    page_title="Serial vs Parallel Matrix Multiplication",
    page_icon="🚀",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<p class="main-header">🚀 Serial vs Parallel Matrix Multiplication</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Real multiprocessing performance comparison using large matrix operations</p>', unsafe_allow_html=True)

# Sidebar
st.sidebar.header("⚙️ Configuration")
st.sidebar.markdown(f"**CPU Cores Available:** {cpu_count()}")
st.sidebar.markdown("---")

# Input parameters
test_range = st.sidebar.slider(
    "Test Range (Matrix Size N×N)",
    min_value=200,
    max_value=2000,
    value=(400, 1000),
    step=50,
    help="⚠️ Matrix size to test. Larger matrices show better parallel benefits"
)

step_size = st.sidebar.selectbox(
    "Step Size",
    options=[50, 100, 200],
    index=1,
    help="Increment between test values"
)

num_processes = st.sidebar.slider(
    "Number of Parallel Processes",
    min_value=2,
    max_value=cpu_count(),
    value=min(4, cpu_count()),
    help="Number of processes for parallel execution"
)

st.sidebar.markdown("---")
st.sidebar.info("""
**How it works:**
- **Serial**: One process calculates matrix multiplication sequentially
- **Parallel**: Multiple processes split rows across CPU cores
- **True parallelism**: Actual CPU cores working simultaneously!

**💡 Tip:** For small matrices (< 300), parallel overhead
makes it slower. Test with matrices ≥ 500 to see real benefits!
""")

# ==================== MATRIX MULTIPLICATION FUNCTIONS ====================

def matrix_multiply_serial(A, B):
    """Serial matrix multiplication using standard numpy"""
    return np.dot(A, B)


def multiply_rows(args):
    """Helper function for parallel execution - multiplies specific rows"""
    A, B, row_indices = args
    return [np.dot(A[i:i+1], B) for i in row_indices]


def matrix_multiply_parallel(A, B, num_proc=4):
    """
    Parallel matrix multiplication using multiprocessing
    Splits rows across separate processes
    """
    n = A.shape[0]
    
    # For small matrices, overhead isn't worth it
    if n < 300:
        return matrix_multiply_serial(A, B)
    
    try:
        # Split rows across processes
        rows_per_process = n // num_proc
        row_chunks = []
        
        for i in range(num_proc):
            start_idx = i * rows_per_process
            if i == num_proc - 1:
                # Last process takes remaining rows
                end_idx = n
            else:
                end_idx = (i + 1) * rows_per_process
            
            row_indices = list(range(start_idx, end_idx))
            row_chunks.append((A, B, row_indices))
        
        # Execute in parallel
        with Pool(processes=num_proc) as pool:
            results = pool.map(multiply_rows, row_chunks)
        
        # Combine results
        C = np.vstack(results)
        return C
        
    except Exception as e:
        # Fallback to serial on error
        st.warning(f"Parallel execution failed, using serial fallback: {e}")
        return matrix_multiply_serial(A, B)


def benchmark_serial(test_values):
    """Run serial benchmark"""
    results = []
    for n in test_values:
        # Generate random matrices
        A = np.random.rand(n, n).astype(np.float64)
        B = np.random.rand(n, n).astype(np.float64)
        
        start = time.perf_counter()
        matrix_multiply_serial(A, B)
        end = time.perf_counter()
        elapsed = (end - start) * 1000  # Convert to milliseconds
        results.append({'n': n, 'time': elapsed})
    return results


def benchmark_parallel(test_values, num_proc):
    """Run parallel benchmark"""
    results = []
    for n in test_values:
        # Generate random matrices
        A = np.random.rand(n, n).astype(np.float64)
        B = np.random.rand(n, n).astype(np.float64)
        
        start = time.perf_counter()
        matrix_multiply_parallel(A, B, num_proc)
        end = time.perf_counter()
        elapsed = (end - start) * 1000  # Convert to milliseconds
        results.append({'n': n, 'time': elapsed})
    return results


# ==================== MAIN APP ====================

# Run benchmark button
if st.button("▶️ Run Benchmark", type="primary", use_container_width=True):
    # Generate test values
    test_values = list(range(test_range[0], test_range[1] + 1, step_size))
    
    st.markdown("---")
    st.subheader("📊 Running Benchmark...")
    
    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Initialize results storage
    serial_results = []
    parallel_results = []
    
    # Run benchmarks
    total_tests = len(test_values)
    
    for idx, n in enumerate(test_values):
        # Update progress
        progress = (idx + 1) / total_tests
        progress_bar.progress(progress)
        status_text.text(f"Testing Matrix Size {n}×{n}... ({idx + 1}/{total_tests})")
        
        # Generate random matrices (same for both tests)
        A = np.random.rand(n, n).astype(np.float64)
        B = np.random.rand(n, n).astype(np.float64)
        
        # Serial benchmark
        start = time.perf_counter()
        matrix_multiply_serial(A, B)
        serial_time = (time.perf_counter() - start) * 1000
        serial_results.append(serial_time)
        
        # Parallel benchmark
        start = time.perf_counter()
        matrix_multiply_parallel(A, B, num_processes)
        parallel_time = (time.perf_counter() - start) * 1000
        parallel_results.append(parallel_time)
    
    # Clear progress indicators
    progress_bar.empty()
    status_text.empty()
    
    # Calculate speedup
    speedup = [s/p for s, p in zip(serial_results, parallel_results)]
    avg_speedup = np.mean(speedup)
    
    # Success message
    st.success(f"✅ Benchmark Complete! Average Speedup: **{avg_speedup:.2f}x**")
    
    # ==================== METRICS ====================
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            label="⏱️ Avg Serial Time",
            value=f"{np.mean(serial_results):.2f} ms"
        )
    
    with col2:
        st.metric(
            label="⚡ Avg Parallel Time",
            value=f"{np.mean(parallel_results):.2f} ms"
        )
    
    with col3:
        st.metric(
            label="🚀 Average Speedup",
            value=f"{avg_speedup:.2f}x",
            delta=f"{(avg_speedup - 1) * 100:.1f}% faster"
        )
    
    # ==================== CHART ====================
    st.markdown("---")
    st.subheader("📈 Performance Comparison")
    
    fig = go.Figure()
    
    # Serial line
    fig.add_trace(go.Scatter(
        x=test_values,
        y=serial_results,
        mode='lines+markers',
        name='Serial',
        line=dict(color='#ef4444', width=3),
        marker=dict(size=8)
    ))
    
    # Parallel line
    fig.add_trace(go.Scatter(
        x=test_values,
        y=parallel_results,
        mode='lines+markers',
        name='Parallel',
        line=dict(color='#10b981', width=3),
        marker=dict(size=8)
    ))
    
    fig.update_layout(
        title="Execution Time vs Matrix Size",
        xaxis_title="Matrix Size (N×N)",
        yaxis_title="Time (milliseconds)",
        hovermode='x unified',
        height=500,
        template='plotly_white'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # ==================== SPEEDUP CHART ====================
    st.subheader("⚡ Speedup Factor")
    
    fig2 = go.Figure()
    
    fig2.add_trace(go.Scatter(
        x=test_values,
        y=speedup,
        mode='lines+markers',
        name='Speedup',
        line=dict(color='#3b82f6', width=3),
        marker=dict(size=8),
        fill='tozeroy',
        fillcolor='rgba(59, 130, 246, 0.2)'
    ))
    
    # Add baseline at 1x
    fig2.add_hline(y=1, line_dash="dash", line_color="gray", 
                   annotation_text="No speedup (1x)")
    
    fig2.update_layout(
        title="Parallel Speedup vs Matrix Size",
        xaxis_title="Matrix Size (N×N)",
        yaxis_title="Speedup Factor (x times faster)",
        hovermode='x unified',
        height=400,
        template='plotly_white'
    )
    
    st.plotly_chart(fig2, use_container_width=True)
    
    # ==================== RESULTS TABLE ====================
    st.markdown("---")
    st.subheader("📋 Detailed Results")
    
    # Create DataFrame
    df = pd.DataFrame({
        'Matrix Size (N×N)': test_values,
        'Serial (ms)': [f"{x:.2f}" for x in serial_results],
        'Parallel (ms)': [f"{x:.2f}" for x in parallel_results],
        'Speedup': [f"{x:.2f}x" for x in speedup]
    })
    
    # Display table
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )
    
    # Download button
    csv = df.to_csv(index=False)
    st.download_button(
        label="📥 Download Results as CSV",
        data=csv,
        file_name="matrix_benchmark_results.csv",
        mime="text/csv"
    )

# ==================== CODE EXAMPLES ====================
st.markdown("---")
st.subheader("💻 Code Implementation")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**🔴 Serial Implementation**")
    st.code("""
def matrix_multiply_serial(A, B):
    '''Single process, sequential'''
    return np.dot(A, B)

# All work done by one process
# Time ∝ N³ (for N×N matrices)
# Uses only one CPU core
    """, language="python")

with col2:
    st.markdown("**🟢 Parallel Implementation**")
    st.code("""
def matrix_multiply_parallel(A, B, num_proc=4):
    '''Multiple processes, row splitting'''
    if n < 300:
        return np.dot(A, B)
    
    # Split rows across processes
    row_chunks = split_rows(A, num_proc)
    
    with Pool(processes=num_proc) as pool:
        results = pool.map(
            multiply_rows, row_chunks
        )
    
    return np.vstack(results)

# Work split across CPU cores
# Each process handles N/p rows
# Time ≈ N³/p + overhead
    """, language="python")

# ==================== INFO SECTION ====================
st.markdown("---")
st.info("""
### 🎯 Key Takeaways

**Serial Execution:**
- ✅ Simple, no overhead
- ❌ Uses only one CPU core
- ❌ Time grows as O(N³) with matrix size

**Parallel Execution:**
- ✅ Uses multiple CPU cores simultaneously
- ✅ Real parallel computation
- ✅ Significant speedup for large matrices (N ≥ 500)
- ⚠️ Has overhead for small matrices (slower for N < 300)

**Why Parallel is Faster for Large Matrices:**
Matrix multiplication can be parallelized by splitting rows across processes. Each CPU core calculates its portion of the result matrix simultaneously. For large matrices, the computation time dominates the multiprocessing overhead, giving you 2x-4x speedup (depending on cores)!

**Overhead vs Benefit:**
For small matrices, the time spent creating processes and communicating data exceeds the computation time. For large matrices (500×500+), you'll see clear speedup as multiple CPU cores work on different rows at the same time!
""")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>Built with Streamlit | Python Multiprocessing | Real CPU Parallelism</p>
</div>
""", unsafe_allow_html=True)


