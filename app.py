"""量子ロボット経路探索デモのStreamlitアプリ."""

from __future__ import annotations

import streamlit as st

from qrobot.training.config import TrainingConfig
from qrobot.training.history import TrainingHistory
from qrobot.training.policy_factory import build_policy
from qrobot.training.trainer import build_env, train
from qrobot.viz import (
    build_action_probability_heatmap,
    build_expectation_curve,
    build_grid_heatmap,
    build_path_animation,
    build_path_comparison,
    build_reward_curve,
)

st.set_page_config(page_title="量子ロボット経路探索", layout="wide")

_MODE_OPTIONS = ["Quantum", "Classical", "両方(比較)"]


def _sidebar_grid_controls() -> dict:
    st.sidebar.header("グリッド設定")
    return dict(
        grid_size=st.sidebar.slider("グリッドサイズ", 3, 10, 5),
        obstacle_rate=st.sidebar.slider("障害物率", 0.0, 0.5, 0.2, 0.05),
        danger_rate=st.sidebar.slider("危険区域率", 0.0, 0.5, 0.1, 0.05),
        seed=st.sidebar.number_input("乱数シード", min_value=0, max_value=9999, value=0, step=1),
    )


def _sidebar_quantum_controls() -> dict:
    st.sidebar.header("量子回路設定")
    n_qubits = st.sidebar.slider("量子ビット数", 2, 8, 4)
    depth = st.sidebar.slider("量子回路の深さ", 1, 5, 2)

    use_finite_shots = st.sidebar.checkbox("有限ショットを使う", value=False)
    shots = st.sidebar.slider("ショット数", 10, 2000, 200, 10) if use_finite_shots else None

    use_noise = st.sidebar.checkbox("ノイズを有効にする", value=False)
    noise_prob = st.sidebar.slider("ノイズ確率(脱分極)", 0.0, 0.3, 0.05, 0.01) if use_noise else 0.0

    return dict(n_qubits=n_qubits, depth=depth, shots=shots, noise_prob=noise_prob)


def _sidebar_training_controls() -> dict:
    st.sidebar.header("学習設定")
    return dict(
        learning_rate=st.sidebar.slider("学習率", 0.001, 0.5, 0.05, 0.001, format="%.3f"),
        gamma=st.sidebar.slider("割引率(γ)", 0.5, 0.999, 0.95, 0.01),
        n_episodes=st.sidebar.slider("エピソード数", 10, 500, 150, 10),
    )


def _sidebar_mode_control() -> str:
    st.sidebar.header("方策の種類")
    return st.sidebar.radio("学習する方策", _MODE_OPTIONS, index=2)


@st.cache_data(show_spinner=False)
def _cached_train(config: TrainingConfig) -> TrainingHistory:
    return train(config)


def _build_configs(
    mode: str, grid_kwargs: dict, quantum_kwargs: dict, train_kwargs: dict
) -> dict[str, TrainingConfig]:
    configs: dict[str, TrainingConfig] = {}
    if mode in ("Quantum", "両方(比較)"):
        configs["quantum"] = TrainingConfig(
            policy_kind="quantum", **grid_kwargs, **quantum_kwargs, **train_kwargs
        )
    if mode in ("Classical", "両方(比較)"):
        configs["classical"] = TrainingConfig(policy_kind="classical", **grid_kwargs, **train_kwargs)
    return configs


def _run_trainings(configs: dict[str, TrainingConfig]) -> dict[str, TrainingHistory]:
    histories: dict[str, TrainingHistory] = {}
    for name, config in configs.items():
        with st.spinner(f"{name} 方策を学習中..."):
            histories[name] = _cached_train(config)
    return histories


def _render_grid_tab(layout) -> None:
    st.plotly_chart(build_grid_heatmap(layout), use_container_width=True)


def _render_action_prob_tab(layout, configs: dict, histories: dict) -> None:
    cols = st.columns(len(histories))
    for col, (name, history) in zip(cols, histories.items()):
        with col:
            st.subheader(name.capitalize())
            policy = build_policy(configs[name])
            fig = build_action_probability_heatmap(layout, policy, history.final_theta)
            st.plotly_chart(fig, use_container_width=True)


def _render_animation_tab(layout, histories: dict) -> None:
    name = st.selectbox("表示する方策", list(histories.keys()))
    history = histories[name]
    fig = build_path_animation(
        layout, history.last_episode.positions, title=f"{name.capitalize()} の移動アニメーション"
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_comparison_tab(layout, histories: dict) -> None:
    if "quantum" not in histories or "classical" not in histories:
        st.info("経路比較には Quantum と Classical の両方を学習してください(「両方(比較)」モードを選択)。")
        return
    fig = build_path_comparison(
        layout, histories["quantum"].last_episode.positions, histories["classical"].last_episode.positions
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_reward_tab(histories: dict) -> None:
    reward_series = {name: history.episode_rewards for name, history in histories.items()}
    st.plotly_chart(build_reward_curve(reward_series), use_container_width=True)

    cols = st.columns(len(histories))
    for col, (name, history) in zip(cols, histories.items()):
        with col:
            st.metric(f"{name.capitalize()} 成功率", f"{history.success_rate:.0%}")


def _render_expectation_tab(histories: dict) -> None:
    if "quantum" not in histories:
        st.info("量子回路の期待値推移を見るには Quantum を学習してください。")
        return
    fig = build_expectation_curve(histories["quantum"].mean_expectations)
    st.plotly_chart(fig, use_container_width=True)


def _render_results(configs: dict, histories: dict) -> None:
    layout = build_env(next(iter(configs.values()))).layout
    tabs = st.tabs(["グリッド構成", "行動確率", "移動アニメーション", "経路比較", "累積報酬", "量子期待値"])
    with tabs[0]:
        _render_grid_tab(layout)
    with tabs[1]:
        _render_action_prob_tab(layout, configs, histories)
    with tabs[2]:
        _render_animation_tab(layout, histories)
    with tabs[3]:
        _render_comparison_tab(layout, histories)
    with tabs[4]:
        _render_reward_tab(histories)
    with tabs[5]:
        _render_expectation_tab(histories)


def main() -> None:
    st.title("量子ロボット経路探索デモ")
    st.caption("変分量子回路(VQC)によるQuantum REINFORCEと、古典MLPによるClassical REINFORCEを比較します。")

    grid_kwargs = _sidebar_grid_controls()
    quantum_kwargs = _sidebar_quantum_controls()
    train_kwargs = _sidebar_training_controls()
    mode = _sidebar_mode_control()

    if st.sidebar.button("学習開始", type="primary"):
        configs = _build_configs(mode, grid_kwargs, quantum_kwargs, train_kwargs)
        st.session_state["configs"] = configs
        st.session_state["histories"] = _run_trainings(configs)

    if "histories" not in st.session_state:
        st.info("サイドバーで設定を選び、「学習開始」を押してください。")
        return

    _render_results(st.session_state["configs"], st.session_state["histories"])


if __name__ == "__main__":
    main()
