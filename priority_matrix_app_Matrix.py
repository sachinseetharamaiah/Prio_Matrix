import numpy as np
import streamlit as st
import pandas as pd

# ---------------- Helper Functions ----------------

def transpose_matrix(input_matrix):
    return np.array(input_matrix).T

def matrix2vec(matrix_raw, pow2matrix):
    matrix_raw = np.array(matrix_raw)
    pow2matrix = np.array(pow2matrix)
    Matrix = matrix_raw * pow2matrix
    return np.sum(Matrix, axis=1).tolist()

def generate_priority_matrices(prio_action):
    n = len(prio_action)

    request_enable = [1]* len(prio_action)

    Mstart_raw = [[0]*n for _ in range(n)]
    Mstop_raw = [[0]*n for _ in range(n)]
    Mfollow_raw = [[0]*n for _ in range(n)]
    Mabort_raw = [[0]*n for _ in range(n)]
    Minhibit_raw = [[0]*n for _ in range(n)]
    Mmutual_wait_raw_8 = [[0]*n for _ in range(n)]
    Mprio_raw = [[0]*n for _ in range(n)]

    prio_action_0 = [[0]*n for _ in range(n)]
    prio_action_4 = [[0]*n for _ in range(n)]
    prio_action_5 = [[0]*n for _ in range(n)]
    prio_action_6 = [[0]*n for _ in range(n)]
    prio_action_8 = [[0]*n for _ in range(n)]
    prio_action_9 = [[0]*n for _ in range(n)]

    for i in range(n):
        for j in range(n):
            val = prio_action[i][j]
            Mstart_raw[i][j]   = 1 if val in (1,3,7) else 0
            Mstop_raw[i][j]    = 1 if val in (2,3) else 0
            Mfollow_raw[i][j]  = 1 if val in (4,6,7) else 0
            Mabort_raw[i][j]   = 1 if val in (5,6) else 0
            Minhibit_raw[i][j] = 1 if val == 9 else 0
            Mmutual_wait_raw_8[i][j] = 1 if val == 8 else 0
            prio_action_0[i][j] = 1 if val == 0 else 0
            prio_action_4[i][j] = 1 if val == 4 else 0
            prio_action_5[i][j] = 1 if val == 5 else 0
            prio_action_6[i][j] = 1 if val == 6 else 0
            prio_action_8[i][j] = 1 if val == 8 else 0
            prio_action_9[i][j] = 1 if val == 9 else 0
    
    prio_action_0 = np.array(prio_action_0)
    prio_action_4 = np.array(prio_action_4)
    prio_action_5 = np.array(prio_action_5)
    prio_action_6 = np.array(prio_action_6)
    prio_action_8 = np.array(prio_action_8)
    prio_action_9 = np.array(prio_action_9)

    Mmutual_wait_raw_8 = np.array(Mmutual_wait_raw_8)
    Mmutual_wait_raw_transposed = Mmutual_wait_raw_8.T
    Mmutual_wait_raw = np.logical_and(
        np.logical_not(np.logical_and(Mmutual_wait_raw_8, Mmutual_wait_raw_transposed)),
        Mmutual_wait_raw_8
    ).astype(int).tolist()

    powers2 = [2 ** i for i in range(n)]
    pow2matrix = [powers2 for _ in range(n)]

    Mstart = matrix2vec(Mstart_raw, pow2matrix)
    Mstop = matrix2vec(Mstop_raw, pow2matrix)
    Mfollow = matrix2vec(Mfollow_raw, pow2matrix)
    Mabort = matrix2vec(Mabort_raw, pow2matrix)
    Minhibit = matrix2vec(Minhibit_raw, pow2matrix)
    Mwait = matrix2vec(Mmutual_wait_raw, pow2matrix)

    pow2matrix = np.array(pow2matrix)
    pow2matrix_transposed = pow2matrix.T

    inverse_eye = pow2matrix != pow2matrix_transposed
    inverse_eye = inverse_eye.astype(int).tolist()

    ones = [1 for _ in range(n)]
    ones = np.array(ones)
    ones_transposed = ones.T
    ones_transposed = ones.reshape((n,1))
    request_enable = np.array(request_enable)

    # Multiply ones and ones_transposed with request_enable to mask rows and columns
    Mprio = (ones * request_enable) * ones_transposed

    Mprio = Mprio.astype(int).tolist()
    Mmutual_wait_raw = np.logical_and(Mmutual_wait_raw_8, Mmutual_wait_raw_transposed)

    for row, row_values in enumerate(Mmutual_wait_raw):
        for col, col_value in enumerate(row_values):
            if col_value != 0:
                Mprio_raw[row][col] = (Mprio[row][col])
            else:
                Mprio_raw[row][col] = 0

    Mprio_raw = np.array(Mprio_raw)

    Mprio_raw = Mprio_raw - Mprio_raw.T
    Mprio_raw = (Mprio_raw > 0).astype(int).tolist()

    import functools
    Mmutual_raw = functools.reduce(
        np.logical_or,
        [
            np.logical_and(prio_action_0, prio_action_5.T),
            prio_action_4,
            prio_action_6,
            prio_action_6.T,
            prio_action_8,
            prio_action_8.T,
            prio_action_9,
            prio_action_9.T
        ]
    ).astype(int).tolist()

    Mmutual_raw = np.logical_and(Mmutual_raw, inverse_eye).astype(int).tolist()

    Mmutual = matrix2vec(Mmutual_raw, pow2matrix)
    Mprio = matrix2vec(Mprio_raw, pow2matrix)

    return Mstart, Mstop, Mfollow, Mabort, Minhibit, Mwait, powers2, Mmutual, Mprio

# ---------------- Streamlit GUI ----------------
st.set_page_config(page_title="Priority Matrix Calculator", layout="wide")

st.title("⚙️ Priority Matrix Calculator")

st.markdown("""
Enter or paste your **prio_action** matrices below.  
Each row should be a list of integers, e.g. `[3,0,0,9]`
""")

# --- Legend ---
with st.expander("📘 Priority Legend"):
    st.markdown("""
    | Value | Meaning |
    |:------:|:--------|
    | 0 | Default / no action |
    | 1 | Start at rising edge |
    | 2 | Stop at falling edge |
    | 3 | Combine 1 + 2 |
    | 4 | Follow / Start at falling edge |
    | 5 | Abort / Stop at rising edge |
    | 6 | Combine 4 + 5 (inverse activation) |
    | 7 | Combine 1 + 4 (either edge) |
    | 8 | Interrupt while active (paused) |
    | 9 | Inhibit while active (abort if necessary) |
    """)

# --- Define labels ---
user_row_labels = [
    "UserControl_ManualRequest",
    "UserControl_MemoryRecallRequest",
    "UserControl_MemorySaveRequest",
    "UserControl_MemoryPrepareRequest",
    "UserControl_NoAutomatic",
    "UserControl_Inhibit",
    "RemoteControl_ManualRequest",
    "RemoteControl_MemoryRecallRequest",
    "RemoteControl_MemorySaveRequest",
    "RemoteControl_MemoryPrepareRequest",
    "RemoteControl_NoAutomatic",
    "RemoteControl_Inhibit",
    "DiagControl_ManualRequest",
    "DiagControl_MemoryRecallRequest",
    "DiagControl_MemorySaveRequest",
    "DiagControl_MemoryPrepareRequest",
    "DiagControl_NoAutomatic",
    "DiagControl_Inhibit"
]

seat_row_labels = [
    "ManualRequest",
    "MemoryRecallRequest",
    "MemorySaveRequest",
    "MemoryPrepareRequest",
    "LastUserRecall",
    "LastUserSave",
    "PinchReaction",
    "System/TimeoutAbort",
    "User/Panic/TipStop",
    "VehFunc1",
    "VehFunc2",
    "VehFunc3",
    "VehFunc4",
    "Inhibit-NoAutomaticrun",
    "Inhibit-Interrupt",
    "Inhibit-Stop",
    "Inhibit-Error"
]

user_col_labels = user_row_labels
seat_col_labels = seat_row_labels

user_prio_action = [[3, 0, 0, 0, 9, 9, 0, 0, 0, 0, 9, 9, 0, 0, 0, 0, 9, 9],
                    [0, 3, 0, 0, 9, 9, 0, 0, 0, 0, 9, 9, 0, 0, 0, 0, 9, 9],
                    [0, 0, 3, 0, 9, 9, 0, 0, 0, 0, 9, 9, 0, 0, 0, 0, 9, 9],
                    [0, 0, 0, 3, 9, 9, 0, 0, 0, 0, 9, 9, 0, 0, 0, 0, 9, 9],
                    [0, 0, 0, 0, 3, 9, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 9],
                    [0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [9, 0, 0, 0, 9, 9, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 9],
                    [0, 9, 0, 0, 9, 9, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 9, 9],
                    [0, 0, 9, 0, 9, 9, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 9, 9],
                    [0, 0, 0, 9, 9, 9, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 9, 9],
                    [0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 9],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0],
                    [9, 0, 0, 0, 9, 9, 9, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0],
                    [0, 9, 0, 0, 9, 9, 0, 9, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0],
                    [0, 0, 9, 0, 9, 9, 0, 0, 9, 0, 0, 0, 0, 0, 3, 0, 0, 0],
                    [0, 0, 0, 9, 9, 9, 0, 0, 0, 9, 0, 0, 0, 0, 0, 3, 0, 0],
                    [0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3]]

seat_prio_action = [[3, 0, 0, 0, 0, 0, 9, 0, 9, 0, 0, 0, 0, 0, 8, 9, 9],
                    [0, 1, 0, 0, 0, 0, 9, 9, 9, 0, 0, 0, 0, 9, 8, 9, 9],
                    [0, 0, 1, 0, 0, 0, 0, 9, 9, 0, 0, 0, 0, 9, 0, 0, 9],
                    [0, 0, 0, 1, 0, 0, 0, 9, 9, 0, 0, 0, 0, 9, 0, 0, 9],
                    [0, 0, 0, 0, 1, 0, 9, 9, 9, 7, 7, 1, 7, 9, 8, 9, 9],
                    [4, 1, 0, 0, 1, 1, 8, 9, 1, 0, 0, 0, 0, 0, 0, 0, 9],
                    [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9],
                    [0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 9, 0, 0, 3, 8, 8, 8, 9, 8, 9, 9],
                    [9, 0, 0, 0, 0, 0, 9, 0, 0, 0, 3, 8, 8, 9, 8, 9, 9],
                    [9, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 3, 8, 9, 8, 9, 9],
                    [9, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 3, 0, 8, 0, 9],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3]]

# --- Initialize matrix ---
if "user_matrix" not in st.session_state:
    st.session_state.user_matrix = pd.DataFrame(
        user_prio_action,
        index=user_row_labels,
        columns=user_col_labels
    )

if "seat_matrix" not in st.session_state:
    st.session_state.seat_matrix = pd.DataFrame(
        seat_prio_action,
        index=seat_row_labels,
        columns=seat_col_labels
    )

user_matrix = st.session_state.user_matrix.copy()
seat_matrix = st.session_state.seat_matrix.copy()

df = pd.DataFrame(user_matrix, index=user_row_labels, columns=user_col_labels)

user_edited_df = st.data_editor(
    df,
    num_rows="fixed",
    key="user_matrix_editor",
    height=680
)

# --- Update session state ---
st.session_state.user_matrix = user_edited_df.values.astype(int)

df = pd.DataFrame(seat_matrix, index=seat_row_labels, columns=seat_col_labels)

seat_edited_df = st.data_editor(
    df,
    num_rows="fixed",
    key="seat_matrix_editor",
    height=660
)

# --- Update session state ---
st.session_state.seat_matrix = seat_edited_df.values.astype(int)

user_input = st.session_state.user_matrix.tolist()
seat_input = st.session_state.seat_matrix.tolist()

if st.button("🔢 Calculate Matrices"):
    try:
        user_prio_action = user_input
        seat_prio_action = seat_input

        st.success("✅ Matrices parsed successfully!")

        # Compute user matrices
        user_Mstart, user_Mstop, user_Mfollow, user_Mabort, user_Minhibit, user_Mwait, user_powers2, user_Mmutual, user_Mprio = generate_priority_matrices(user_prio_action)

        # Compute seat matrices
        seat_Mstart, seat_Mstop, seat_Mfollow, seat_Mabort, seat_Minhibit, seat_Mwait, seat_powers2, seat_Mmutual, seat_Mprio = generate_priority_matrices(seat_prio_action)

        st.markdown("### 📊 **User Matrices**")
        st.markdown(f"**user_Mstart:**   `{user_Mstart}`")
        st.markdown(f"**user_Mstop:** `{user_Mstop}`")
        st.markdown(f"**user_Minhibit:** `{user_Minhibit}`")
        st.markdown(f"**user_Mfollow:** `{user_Mfollow}`")
        st.markdown(f"**user_Mabort:** `{user_Mabort}`")
        st.markdown(f"**user_Mmutu:** `{user_Mmutual}`")
        st.markdown(f"**user_Mwait:** `{user_Mwait}`")
        st.markdown(f"**user_Mprio:** `{user_Mprio}`")
        st.markdown(f"**user_Powers2:** `{user_powers2}`")

        st.markdown("### 📊 **Seat Matrices**")
        st.markdown(f"**seat_Mstart:**   `{seat_Mstart}`")
        st.markdown(f"**seat_Mstop:** `{seat_Mstop}`")
        st.markdown(f"**seat_Minhibit:** `{seat_Minhibit}`")
        st.markdown(f"**seat_Mfollow:** `{seat_Mfollow}`")
        st.markdown(f"**seat_Mabort:** `{seat_Mabort}`")
        st.markdown(f"**seat_Mmutu:** `{seat_Mmutual}`")
        st.markdown(f"**seat_Mwait:** `{seat_Mwait}`")
        st.markdown(f"**seat_Mprio:** `{seat_Mprio}`")
        st.markdown(f"**seat_Powers2:** `{seat_powers2}`")

    except Exception as e:
        st.error(f"❌ Error: {e}")
