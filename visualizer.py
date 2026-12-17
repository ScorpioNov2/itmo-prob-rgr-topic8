"""Модуль для построения графиков по результатам симуляции (Тема 8).

Используем объектный подход Matplotlib (Figure -> Axes -> Artist).
Функции вроде plt.plot() или plt.title() не применяем.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Режим сохранения в файл без открытия окна

import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import numpy as np
import pandas as pd

import config
from generator_stub import make_stub_data


def _normal_pdf(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    """Считаем плотность нормального распределения для кривой на графике."""
    coeff = 1.0 / (std * np.sqrt(2.0 * np.pi))
    exponent = -0.5 * ((x - mean) / std) ** 2
    return coeff * np.exp(exponent)


def _plot_base_hist(
    base_data: dict,
    base_theory: pd.DataFrame,
    max_days: float,
    max_budget: float,
    out_path: Path,
) -> None:
    """График 1: Гистограммы сроков и бюджета для базового плана (BASE)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300)

    specs = [
        (
            axes[0],
            base_data["T_total"],
            float(base_theory.loc["T_total", "mean"]),
            float(base_theory.loc["T_total", "std"]),
            max_days,
            f"Лимит: {max_days:.0f} дн.",
            "Общий срок T_total, дни",
            "Срок проекта (BASE)",
            "#2b6cb0",
        ),
        (
            axes[1],
            base_data["C_total"],
            float(base_theory.loc["C_total", "mean"]),
            float(base_theory.loc["C_total", "std"]),
            max_budget,
            f"Лимит: {max_budget:.0f} тыс. руб.",
            "Общая стоимость C_total, тыс. руб.",
            "Стоимость проекта (BASE)",
            "#2f855a",
        ),
    ]

    for ax, sample, mu, sigma, limit, limit_label, xlabel, title, color in specs:
        ax.hist(
            sample,
            bins=40,
            density=True,
            color=color,
            alpha=0.55,
            edgecolor="white",
            linewidth=0.6,
            label="Симуляция (Монте-Карло)",
        )

        x_min = min(float(np.min(sample)), mu - 3.5 * sigma)
        x_max = max(float(np.max(sample)), mu + 3.5 * sigma, limit * 1.03)
        x_grid = np.linspace(x_min, x_max, 300)
        y_norm = _normal_pdf(x_grid, mu, sigma)

        ax.plot(
            x_grid,
            y_norm,
            color="#1a202c",
            linewidth=2.0,
            label=f"Норм. кривая (μ={mu:.1f}, σ={sigma:.1f})",
        )
        ax.axvline(
            limit,
            color="#c53030",
            linestyle="--",
            linewidth=2.0,
            label=limit_label,
        )

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Плотность вероятности", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "Базовый сценарий (BASE): итоги симуляции и лимиты",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_comparison(
    base_data: dict,
    accel_data: dict,
    max_days: float,
    max_budget: float,
    out_path: Path,
) -> None:
    """График 2: Сравнение планов BASE и ACCEL на одном графике."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300)

    specs = [
        (
            axes[0],
            base_data["T_total"],
            accel_data["T_total"],
            max_days,
            f"Лимит: {max_days:.0f} дн.",
            "Общий срок T_total, дни",
            "Сроки: BASE и ACCEL",
        ),
        (
            axes[1],
            base_data["C_total"],
            accel_data["C_total"],
            max_budget,
            f"Лимит: {max_budget:.0f} тыс. руб.",
            "Общая стоимость C_total, тыс. руб.",
            "Затраты: BASE и ACCEL",
        ),
    ]

    for ax, base_arr, accel_arr, limit, limit_label, xlabel, title in specs:
        low = min(float(np.min(base_arr)), float(np.min(accel_arr)))
        high = max(float(np.max(base_arr)), float(np.max(accel_arr)))
        bins = np.linspace(low, high, 42)

        ax.hist(
            base_arr,
            bins=bins,
            density=True,
            alpha=0.5,
            color="#3182ce",
            edgecolor="white",
            linewidth=0.5,
            label="BASE (обычный план)",
        )
        ax.hist(
            accel_arr,
            bins=bins,
            density=True,
            alpha=0.5,
            color="#dd6b20",
            edgecolor="white",
            linewidth=0.5,
            label="ACCEL (ускорение dev)",
        )
        ax.axvline(
            limit,
            color="#c53030",
            linestyle="--",
            linewidth=2.0,
            label=limit_label,
        )

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Плотность вероятности", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "Сравнение BASE и ACCEL: выигрыш по времени против роста затрат",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_stages_boxplot(base_data: dict, out_path: Path) -> None:
    """График 3: Разброс сроков и затрат по каждому из 4 этапов."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300)

    stage_labels = [
        "design\n(Дизайн)",
        "dev\n(Разработка)",
        "qa\n(Тесты)",
        "mkt\n(Маркетинг)",
    ]

    t_series = [base_data[f"T_{stage}"] for stage in config.STAGES]
    c_series = [base_data[f"C_{stage}"] for stage in config.STAGES]

    configs = [
        (
            axes[0],
            t_series,
            "Срок этапа, дни",
            "Разброс сроков по этапам (BASE)",
            "#63b3ed",
        ),
        (
            axes[1],
            c_series,
            "Стоимость этапа, тыс. руб.",
            "Разброс затрат по этапам (BASE)",
            "#68d391",
        ),
    ]

    for ax, series, ylabel, title, box_color in configs:
        bp = ax.boxplot(
            series,
            tick_labels=stage_labels,
            patch_artist=True,
            showmeans=True,
            meanprops={
                "marker": "D",
                "markerfacecolor": "#c53030",
                "markeredgecolor": "#c53030",
                "markersize": 5,
            },
            medianprops={"color": "#1a202c", "linewidth": 1.8},
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(box_color)
            patch.set_alpha(0.65)

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(
        "Сколько времени и денег занимает каждый этап (BASE)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_convergence(
    base_data: dict,
    base_theory: pd.DataFrame,
    out_path: Path,
) -> None:
    """График 4: Как среднее время сходится к теоретическому с ростом числа опытов."""
    t_total = base_data["T_total"]
    n_total = len(t_total)
    start_n = min(100, n_total)

    n_values = np.arange(start_n, n_total + 1)
    cumulative_sum = np.cumsum(t_total)
    running_mean = cumulative_sum[start_n - 1 :] / n_values

    theoretical_mean = float(base_theory.loc["T_total", "mean"])

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=300)

    ax.plot(
        n_values,
        running_mean,
        color="#2b6cb0",
        linewidth=1.6,
        label="Среднее по симуляции",
    )
    ax.axhline(
        theoretical_mean,
        color="#c53030",
        linestyle="--",
        linewidth=2.0,
        label=f"Теория E[T_total] = {theoretical_mean:.2f} дн.",
    )

    ax.set_title(
        "Сходимость среднего срока T_total (BASE) при увеличении числа прогонов N",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("Количество прогонов N", fontsize=10)
    ax.set_ylabel("Средний срок, дни", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=9.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def build_all_plots(
    base_data: dict,
    accel_data: dict,
    base_theory: pd.DataFrame,
    max_days: float,
    max_budget: float,
    output_dir: str = "plots",
) -> list[str]:
    """Строит 4 графика и возвращает список путей к файлам."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = [out_dir / fname for fname in config.PLOT_FILENAMES]

    _plot_base_hist(base_data, base_theory, max_days, max_budget, paths[0])
    _plot_comparison(base_data, accel_data, max_days, max_budget, paths[1])
    _plot_stages_boxplot(base_data, paths[2])
    _plot_convergence(base_data, base_theory, paths[3])

    return [str(p) for p in paths]


def _plot_optimization_curve(
    opt_result: dict,
    out_path: Path,
) -> None:
    """График 5: Поиск оптимального уровня ускорения alpha* (максимум P_success)."""
    curve = opt_result["curve"]
    best = opt_result["best"]

    alphas = np.array([row["alpha"] * 100.0 for row in curve])
    p_success = np.array([row["P_success"] * 100.0 for row in curve])
    p_days = np.array([row["P_over_days"] * 100.0 for row in curve])
    p_budget = np.array([row["P_over_budget"] * 100.0 for row in curve])

    best_alpha = best["alpha"] * 100.0
    best_success = best["P_success"] * 100.0

    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=300)

    ax.plot(
        alphas,
        p_success,
        color="#2f855a",
        linewidth=2.5,
        label="Полный успех P(T ≤ 60 и C ≤ 1200)",
    )
    ax.plot(
        alphas,
        p_days,
        color="#2b6cb0",
        linewidth=1.8,
        linestyle="--",
        label="Риск срока P(T > 60 дн.)",
    )
    ax.plot(
        alphas,
        p_budget,
        color="#dd6b20",
        linewidth=1.8,
        linestyle="--",
        label="Риск бюджета P(C > 1200 тыс. руб.)",
    )

    ax.axvline(best_alpha, color="#c53030", linestyle=":", linewidth=1.8)
    ax.scatter(
        [best_alpha],
        [best_success],
        color="#c53030",
        s=75,
        zorder=5,
        label=f"Оптимум α* = {best['alpha']:.2f} (P_success = {best_success:.2f}%)",
    )

    ax.annotate(
        f"Максимум: {best_success:.2f}%\n(α* = {best['alpha']:.2f})",
        xy=(best_alpha, best_success),
        xytext=(best_alpha + 12.0, best_success + 3.5),
        fontsize=9.5,
        fontweight="bold",
        color="#1a202c",
        arrowprops={"arrowstyle": "->", "color": "#c53030", "lw": 1.3},
    )

    ax.set_title(
        "Компромисс «срок — бюджет»: поиск оптимального ускорения dev (α*)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Доля ускорения этапа dev от BASE к ACCEL (α), %", fontsize=10)
    ax.set_ylabel("Вероятность, %", fontsize=10)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, max(78.0, float(np.max(p_success)) + 12.0))
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_comparison_3_scenarios(
    base_data: dict,
    opt_data: dict,
    accel_data: dict,
    best_alpha: float,
    max_days: float,
    max_budget: float,
    out_path: Path,
) -> None:
    """График 6: Сравнение гистограмм BASE, OPTIMAL (alpha*) и ACCEL."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)

    specs = [
        (
            axes[0],
            base_data["T_total"],
            opt_data["T_total"],
            accel_data["T_total"],
            max_days,
            f"Лимит: {max_days:.0f} дн.",
            "Общий срок T_total, дни",
            f"Сроки: BASE, OPTIMAL (α*={best_alpha:.2f}) и ACCEL",
        ),
        (
            axes[1],
            base_data["C_total"],
            opt_data["C_total"],
            accel_data["C_total"],
            max_budget,
            f"Лимит: {max_budget:.0f} тыс. руб.",
            "Общая стоимость C_total, тыс. руб.",
            f"Затраты: BASE, OPTIMAL (α*={best_alpha:.2f}) и ACCEL",
        ),
    ]

    for ax, b_arr, o_arr, a_arr, limit, limit_label, xlabel, title in specs:
        low = min(float(np.min(b_arr)), float(np.min(o_arr)), float(np.min(a_arr)))
        high = max(float(np.max(b_arr)), float(np.max(o_arr)), float(np.max(a_arr)))
        bins = np.linspace(low, high, 42)

        ax.hist(b_arr, bins=bins, density=True, alpha=0.40, color="#3182ce", edgecolor="white", lw=0.4, label="BASE (α = 0,00)")
        ax.hist(a_arr, bins=bins, density=True, alpha=0.40, color="#dd6b20", edgecolor="white", lw=0.4, label="ACCEL (α = 1,00)")
        ax.hist(o_arr, bins=bins, density=True, alpha=0.62, color="#2f855a", edgecolor="white", lw=0.5, label=f"OPTIMAL (α* = {best_alpha:.2f})")
        ax.axvline(limit, color="#c53030", linestyle="--", linewidth=2.0, label=limit_label)

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Плотность вероятности", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        f"Сравнение трёх сценариев: BASE, OPTIMAL (α* = {best_alpha:.2f}) и ACCEL",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_joint_density_3_scenarios(
    base_data: dict,
    opt_data: dict,
    accel_data: dict,
    best_alpha: float,
    max_days: float,
    max_budget: float,
    out_path: Path,
) -> None:
    """График 7: Совместное 2D-распределение (T_total, C_total) для трёх сценариев."""
    t_base, c_base = base_data["T_total"], base_data["C_total"]
    t_opt, c_opt = opt_data["T_total"], opt_data["C_total"]
    t_accel, c_accel = accel_data["T_total"], accel_data["C_total"]

    fig, ax = plt.subplots(figsize=(6.5, 6.5), dpi=300)
    bg_color = "#0D131F"
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    xmin, xmax = 34.0, 76.0
    ymin, ymax = 760.0, 1520.0

    ax.fill_between([xmin, max_days], ymin, max_budget, color="#14362E", alpha=0.65, zorder=1)

    gx = np.linspace(36, 74, 11)
    gy = np.linspace(800, 1480, 13)
    gx_dot, gy_dot = np.meshgrid(gx, gy)
    ax.scatter(gx_dot, gy_dot, s=4, color="#2A364B", alpha=0.55, zorder=1)

    idx = np.arange(0, len(t_base), 4)
    ax.scatter(t_base[idx], c_base[idx], s=3.5, color="#3B82F6", alpha=0.22, zorder=2)
    ax.scatter(t_accel[idx], c_accel[idx], s=3.5, color="#F97316", alpha=0.22, zorder=2)
    ax.scatter(t_opt[idx], c_opt[idx], s=4.0, color="#2ECC71", alpha=0.28, zorder=3)

    xx, yy = np.mgrid[xmin:xmax:140j, ymin:ymax:140j]
    positions = np.vstack([xx.ravel(), yy.ravel()])

    def _draw_contours(t_arr: np.ndarray, c_arr: np.ndarray, colors_list: list[str], linewidths: list[float]) -> None:
        kde = gaussian_kde(np.vstack([t_arr, c_arr]), bw_method=0.28)
        zz = np.reshape(kde(positions).T, xx.shape)
        z_max = zz.max()
        levels = [z_max * f for f in (0.12, 0.30, 0.52, 0.76)]
        ax.contour(xx, yy, zz, levels=levels, colors=colors_list, linewidths=linewidths, zorder=4)

    _draw_contours(t_base, c_base, ["#1D4ED8", "#3B82F6", "#60A5FA", "#DBEAFE"], [0.9, 1.1, 1.3, 1.8])
    _draw_contours(t_accel, c_accel, ["#C2410C", "#EA580C", "#FB923C", "#FFEDD5"], [0.9, 1.1, 1.3, 1.8])
    _draw_contours(t_opt, c_opt, ["#15803D", "#22C55E", "#4ADE80", "#DCFCE7"], [1.0, 1.2, 1.5, 2.0])

    ax.axvline(max_days, color="#718096", linestyle="--", linewidth=1.3, zorder=5)
    ax.axhline(max_budget, color="#718096", linestyle="--", linewidth=1.3, zorder=5)

    m_base = (float(np.mean(t_base)), float(np.mean(c_base)))
    m_opt = (float(np.mean(t_opt)), float(np.mean(c_opt)))
    m_accel = (float(np.mean(t_accel)), float(np.mean(c_accel)))

    ax.scatter(*m_base, s=65, color="#3B82F6", edgecolor="white", linewidth=1.6, zorder=7)
    ax.scatter(*m_opt, s=75, color="#2ECC71", edgecolor="white", linewidth=1.8, zorder=8)
    ax.scatter(*m_accel, s=65, color="#F97316", edgecolor="white", linewidth=1.6, zorder=7)

    ax.annotate("", xy=m_opt, xytext=m_base, arrowprops={"arrowstyle": "->", "color": "white", "lw": 1.8, "shrinkA": 6, "shrinkB": 6}, zorder=6)
    ax.annotate("", xy=m_accel, xytext=m_opt, arrowprops={"arrowstyle": "->", "color": "#CBD5E1", "lw": 1.4, "ls": "--", "shrinkA": 6, "shrinkB": 6}, zorder=6)

    p_succ_opt = float(np.mean((t_opt <= max_days) & (c_opt <= max_budget))) * 100.0

    ax.annotate(
        f"ACCEL (ускорение dev)\n{m_accel[0]:.1f} дн. | {m_accel[1]:.0f} тыс. ₽",
        xy=m_accel, xytext=(35.5, 1415.0),
        fontsize=8, fontweight="bold", color="#FDBA74",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#171E2E", "edgecolor": "#F97316", "lw": 1.2},
        arrowprops={"arrowstyle": "-", "color": "#F97316", "ls": ":", "lw": 1.1},
        zorder=9,
    )
    ax.annotate(
        f"OPTIMAL (α* = {best_alpha:.2f})\n{m_opt[0]:.1f} дн. | {m_opt[1]:.0f} тыс. ₽ ({p_succ_opt:.2f}%)",
        xy=m_opt, xytext=(35.2, 915.0),
        fontsize=8, fontweight="bold", color="#86EFAC",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#112922", "edgecolor": "#2ECC71", "lw": 1.4},
        arrowprops={"arrowstyle": "-", "color": "#2ECC71", "ls": ":", "lw": 1.1},
        zorder=9,
    )
    ax.annotate(
        f"BASE (базовый план)\n{m_base[0]:.1f} дн. | {m_base[1]:.0f} тыс. ₽",
        xy=m_base, xytext=(55.8, 840.0),
        fontsize=8, fontweight="bold", color="#93C5FD",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#171E2E", "edgecolor": "#3B82F6", "lw": 1.2},
        arrowprops={"arrowstyle": "-", "color": "#3B82F6", "ls": ":", "lw": 1.1},
        zorder=9,
    )

    ax.text(60.7, 1495, f"ЛИМИТ {max_days:.0f} ДН.", color="#94A3B8", fontsize=8, fontweight="bold")
    ax.text(65.0, 1212, f"ЛИМИТ {max_budget:.0f} ТЫС. ₽", color="#94A3B8", fontsize=8, fontweight="bold")
    ax.text(35.5, 780, f"ЗОНА УСПЕХА: T ≤ {max_days:.0f} дн., C ≤ {max_budget:.0f} тыс. ₽", color="#34D399", fontsize=8, fontweight="bold")

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.axis("off")

    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(out_path, dpi=300, facecolor=bg_color)
    plt.close(fig)


def _plot_cdf_3_scenarios(
    base_data: dict,
    opt_data: dict,
    accel_data: dict,
    best_alpha: float,
    max_days: float,
    max_budget: float,
    out_path: Path,
) -> None:
    """График 8: Эмпирические функции распределения (ECDF) для BASE, OPTIMAL (alpha*) и ACCEL."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)

    specs = [
        (
            axes[0],
            base_data["T_total"],
            opt_data["T_total"],
            accel_data["T_total"],
            max_days,
            f"Лимит: {max_days:.0f} дн.",
            "Общий срок T_total, дни",
            f"ECDF сроков: BASE, OPTIMAL (α={best_alpha:.2f}) и ACCEL",
        ),
        (
            axes[1],
            base_data["C_total"],
            opt_data["C_total"],
            accel_data["C_total"],
            max_budget,
            f"Лимит: {max_budget:.0f} тыс. руб.",
            "Общая стоимость C_total, тыс. руб.",
            f"ECDF затрат: BASE, OPTIMAL (α={best_alpha:.2f}) и ACCEL",
        ),
    ]

    for ax, b_arr, o_arr, a_arr, limit, limit_label, xlabel, title in specs:
        n = len(b_arr)
        y_cdf = np.arange(1, n + 1) / n * 100.0

        b_sorted = np.sort(b_arr)
        o_sorted = np.sort(o_arr)
        a_sorted = np.sort(a_arr)

        ax.plot(b_sorted, y_cdf, color="#3182ce", linewidth=2.0, label="BASE (α = 0.00)")
        ax.plot(a_sorted, y_cdf, color="#dd6b20", linewidth=2.0, label="ACCEL (α = 1.00)")
        ax.plot(
            o_sorted,
            y_cdf,
            color="#2f855a",
            linewidth=2.5,
            label=f"OPTIMAL (α = {best_alpha:.2f})",
        )

        # Вертикальная линия лимита и горизонтальная отметка P95
        ax.axvline(limit, color="#c53030", linestyle="--", linewidth=1.8, label=limit_label)
        ax.axhline(95.0, color="#718096", linestyle=":", linewidth=1.3, label="Квантиль 95% (P95)")

        # Точки пересечения кривых с лимитом (вероятность уложиться в лимит)
        for arr_sorted, col in (
            (b_sorted, "#3182ce"),
            (o_sorted, "#2f855a"),
            (a_sorted, "#dd6b20"),
        ):
            p_ok = float(np.mean(arr_sorted <= limit) * 100.0)
            ax.scatter([limit], [p_ok], color=col, edgecolor="white", s=45, zorder=5)

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Накопленная вероятность F(x), %", fontsize=10)
        ax.set_ylim(0, 102)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="lower right", fontsize=8.5)

    fig.suptitle(
        f"Функции распределения (CDF): BASE, OPTIMAL (α={best_alpha:.2f}) и ACCEL",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_kde_3_scenarios(
    base_data: dict,
    opt_data: dict,
    accel_data: dict,
    best_alpha: float,
    max_days: float,
    max_budget: float,
    out_path: Path,
) -> None:
    """График 9: Сглаженные кривые плотности (KDE / колокол) для BASE, OPTIMAL и ACCEL."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)

    specs = [
        (
            axes[0],
            base_data["T_total"],
            opt_data["T_total"],
            accel_data["T_total"],
            max_days,
            f"Лимит: {max_days:.0f} дн.",
            "Общий срок T_total, дни",
            f"Плотность сроков (KDE): BASE, OPTIMAL (α={best_alpha:.2f}) и ACCEL",
        ),
        (
            axes[1],
            base_data["C_total"],
            opt_data["C_total"],
            accel_data["C_total"],
            max_budget,
            f"Лимит: {max_budget:.0f} тыс. руб.",
            "Общая стоимость C_total, тыс. руб.",
            f"Плотность затрат (KDE): BASE, OPTIMAL (α={best_alpha:.2f}) и ACCEL",
        ),
    ]

    for ax, b_arr, o_arr, a_arr, limit, limit_label, xlabel, title in specs:
        low = min(float(np.min(b_arr)), float(np.min(o_arr)), float(np.min(a_arr)))
        high = max(float(np.max(b_arr)), float(np.max(o_arr)), float(np.max(a_arr)))
        xs = np.linspace(low, high, 300)

        curves = [
            (b_arr, "#3182ce", "BASE (α = 0.00)", 0.15, 2.0),
            (a_arr, "#dd6b20", "ACCEL (α = 1.00)", 0.15, 2.0),
            (o_arr, "#2f855a", f"OPTIMAL (α = {best_alpha:.2f})", 0.25, 2.5),
        ]

        for arr, col, lbl, fill_alpha, lw in curves:
            kde = gaussian_kde(arr)
            ys = kde(xs)
            ax.plot(xs, ys, color=col, linewidth=lw, label=lbl)
            ax.fill_between(xs, ys, color=col, alpha=fill_alpha)

        ax.axvline(limit, color="#c53030", linestyle="--", linewidth=2.0, label=limit_label)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Плотность вероятности", fontsize=10)
        ax.set_ylim(bottom=0)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        f"Кривые плотности (PDF): BASE, OPTIMAL (α={best_alpha:.2f}) и ACCEL",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_kde_slide_dark(
    base_data: dict,
    opt_data: dict,
    accel_data: dict,
    best_alpha: float,
    max_days: float,
    out_path: Path,
) -> None:
    """График 10: Минималистичные кривые плотности сроков T_total (в стиле слайда)."""
    fig, ax = plt.subplots(figsize=(9.6, 5.8), dpi=300)
    bg_color = "#0D131F"
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    t_base = base_data["T_total"]
    t_opt = opt_data["T_total"]
    t_accel = accel_data["T_total"]

    xmin, xmax = 34.0, 76.0
    xs = np.linspace(xmin, xmax, 400)

    kde_accel = gaussian_kde(t_accel, bw_method=0.35)(xs)
    kde_opt = gaussian_kde(t_opt, bw_method=0.35)(xs)
    kde_base = gaussian_kde(t_base, bw_method=0.35)(xs)

    # Отрисовка кривых и полупрозрачной заливки (порядок слоёв как на макете)
    curves = [
        (kde_accel, "#F97316", 0.22, 2.8, 2),
        (kde_opt, "#22C55E", 0.24, 2.8, 3),
        (kde_base, "#60A5FA", 0.22, 2.8, 4),
    ]
    for ys, color, fill_alpha, lw, z in curves:
        ax.plot(xs, ys, color=color, linewidth=lw, zorder=z)
        ax.fill_between(xs, 0, ys, color=color, alpha=fill_alpha, zorder=z - 1)

    # Вертикальная пунктирная линия лимита (60 дн.)
    ax.axvline(
        max_days,
        color="#22C55E",
        linestyle=(0, (5, 4)),
        linewidth=2.0,
        zorder=5,
    )

    y_max = max(float(np.max(kde_accel)), float(np.max(kde_opt)), float(np.max(kde_base)))
    alpha_str = f"{best_alpha:.2f}".replace(".", ",")

    # Прямые подписи у вершин и справа от кривых
    idx_accel = int(np.argmax(kde_accel))
    ax.text(
        xs[idx_accel],
        kde_accel[idx_accel] + y_max * 0.035,
        "ACCEL",
        color="#F97316",
        fontsize=12,
        fontweight="bold",
        ha="center",
        va="bottom",
        zorder=6,
    )

    idx_opt = int(np.argmax(kde_opt))
    ax.text(
        xs[idx_opt],
        kde_opt[idx_opt] + y_max * 0.035,
        f"OPTIMAL (α*={alpha_str})",
        color="#4ADE80",
        fontsize=12,
        fontweight="bold",
        ha="center",
        va="bottom",
        zorder=6,
    )

    ax.text(
        max_days + 0.8,
        y_max * 0.85,
        f"{max_days:.0f} дн.",
        color="#4ADE80",
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=6,
    )

    # Подпись BASE на правом склоне синей кривой
    idx_base_label = int(np.argmin(np.abs(xs - (max_days + 2.3))))
    ax.text(
        xs[idx_base_label] + 0.4,
        kde_base[idx_base_label],
        "BASE",
        color="#60A5FA",
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=6,
    )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(0, y_max * 1.14)
    ax.axis("off")

    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(out_path, dpi=300, facecolor=bg_color)
    plt.close(fig)


def build_optimization_plots(
    base_data: dict,
    opt_data: dict,
    accel_data: dict,
    opt_result: dict,
    max_days: float,
    max_budget: float,
    output_dir: str = "plots",
) -> list[str]:
    """Построить 4 дополнительных графика оптимизации (не нарушая Contract v2.1)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_alpha = float(opt_result["best"]["alpha"])

    p5 = out_dir / "plot_5_optimization.png"
    p6 = out_dir / "plot_6_comparison_3.png"
    p7 = out_dir / "plot_7_joint_density_3.png"
    p8 = out_dir / "plot_8_cdf_3.png"
    p9 = out_dir / "plot_9_kde_3.png"
    p10 = out_dir / "plot_10_kde_slide.png"

    _plot_optimization_curve(opt_result, p5)
    _plot_comparison_3_scenarios(
        base_data, opt_data, accel_data, best_alpha, max_days, max_budget, p6
    )
    _plot_joint_density_3_scenarios(
        base_data, opt_data, accel_data, best_alpha, max_days, max_budget, p7
    )
    _plot_cdf_3_scenarios(
        base_data, opt_data, accel_data, best_alpha, max_days, max_budget, p8
    )
    _plot_kde_3_scenarios(
        base_data, opt_data, accel_data, best_alpha, max_days, max_budget, p9
    )
    _plot_kde_slide_dark(
        base_data, opt_data, accel_data, best_alpha, max_days, p10
    )

    return [str(p5), str(p6), str(p7), str(p8), str(p9), str(p10)]


if __name__ == "__main__":
    stub_base = make_stub_data(config.BASE_PARAMS, n_sim=config.N_SIM)
    stub_accel = make_stub_data(config.ACCEL_PARAMS, n_sim=config.N_SIM)
    ref_df = pd.read_csv("theory_reference.csv")
    base_ref = (
        ref_df[ref_df["scenario"] == "BASE"]
        .set_index("variable")
        .loc[list(config.SIM_KEYS), list(config.THEORY_COLUMNS)]
    )
    created = build_all_plots(
        stub_base,
        stub_accel,
        base_ref,
        config.MAX_DAYS,
        config.MAX_BUDGET,
        output_dir="plots",
    )
    print("Готово, созданы файлы:", created)
