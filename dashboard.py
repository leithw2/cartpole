import tkinter as tk
import queue
from collections import deque


class Dashboard:

    def __init__(self, data_queue):

        self.data_queue = data_queue

        self.root = tk.Tk()
        self.root.title("PPO Training Dashboard")
        self.root.geometry("1500x900")
        self.root.configure(bg="#111111")

        self.running = True

        # =====================================================
        # HISTORIAL
        # =====================================================

        MAX_HISTORY = 300

        self.history = {

            "rollout": deque(maxlen=MAX_HISTORY),

            "mean_reward": deque(maxlen=MAX_HISTORY),

            # Entropy
            "entropy_mean": deque(maxlen=MAX_HISTORY),
            "entropy_std": deque(maxlen=MAX_HISTORY),
            "entropy_min": deque(maxlen=MAX_HISTORY),
            "entropy_max": deque(maxlen=MAX_HISTORY),

            # PPO
            "ratio": deque(maxlen=MAX_HISTORY),
            "clip": deque(maxlen=MAX_HISTORY),

            # TD Error
            "td_mean": deque(maxlen=MAX_HISTORY),
            "td_std": deque(maxlen=MAX_HISTORY),
            "td_max": deque(maxlen=MAX_HISTORY),

            # Advantages
            "adv_mean": deque(maxlen=MAX_HISTORY),
            "adv_std": deque(maxlen=MAX_HISTORY),
            "adv_max": deque(maxlen=MAX_HISTORY),
            "adv_min": deque(maxlen=MAX_HISTORY),

            # Critic
            "loss": deque(maxlen=MAX_HISTORY),

            # Value / Target
            "value_mean": deque(maxlen=MAX_HISTORY),
            "target_mean": deque(maxlen=MAX_HISTORY),
        }
        

        # =====================================================
        # COLORES
        # =====================================================

        self.bg = "#111111"
        self.panel_bg = "#181818"
        self.grid_color = "#292929"

        self.text = "#dddddd"
        self.blue = "#4da6ff"
        self.orange = "#ff9f43"
        self.green = "#4cd97b"
        self.red = "#ff5c5c"
        self.yellow = "#ffd166"

        # =====================================================
        # TITULO
        # =====================================================

        title = tk.Label(
            self.root,
            text="PPO TRAINING DASHBOARD",
            font=("Consolas", 20, "bold"),
            fg=self.text,
            bg=self.bg
        )

        title.pack(
            pady=(10, 5)
        )

        # =====================================================
        # INFORMACION
        # =====================================================

        self.info_frame = tk.Frame(
            self.root,
            bg=self.panel_bg
        )

        self.info_frame.pack(
            fill=tk.X,
            padx=10,
            pady=5
        )

        self.labels = {}

        names = [
            "Rollout",
            "Mean Reward",
            "Entropy",
            "PPO Ratio",
            "Clip %",
            "TD Mean",
            "TD Max",
            "Adv Std",
            "Value",
            "Target",
            "Critic Loss"
        ]

        for i, name in enumerate(names):

            row = i // 6
            column = (i % 6) * 2

            tk.Label(
                self.info_frame,
                text=name,
                font=("Consolas", 10, "bold"),
                fg="#999999",
                bg=self.panel_bg
            ).grid(
                row=row,
                column=column,
                padx=(15, 3),
                pady=7
            )

            value = tk.Label(
                self.info_frame,
                text="0",
                font=("Consolas", 11, "bold"),
                fg=self.text,
                bg=self.panel_bg,
                width=10
            )

            value.grid(
                row=row,
                column=column + 1,
                padx=(0, 15),
                pady=7
            )

            self.labels[name] = value

        # =====================================================
        # GRAFICAS
        # =====================================================

        self.graph_frame = tk.Frame(
            self.root,
            bg=self.bg
        )

        self.graph_frame.pack(
            fill=tk.BOTH,
            expand=True,
            padx=10,
            pady=5
        )

        self.canvases = {}

        graph_names = [

            "Mean Reward",
            "Entropy",
            "PPO Ratio",

            "Clip Fraction",
            "TD Error",
            "Advantages",

            "Value vs Target",
            "Critic Loss"
        ]

        for index, name in enumerate(graph_names):

            row = index // 3
            column = index % 3

            frame = tk.Frame(
                self.graph_frame,
                bg=self.panel_bg,
                bd=0
            )

            frame.grid(
                row=row,
                column=column,
                sticky="nsew",
                padx=4,
                pady=4
            )

            self.graph_frame.grid_rowconfigure(
                row,
                weight=1
            )

            self.graph_frame.grid_columnconfigure(
                column,
                weight=1
            )

            title = tk.Label(
                frame,
                text=name.upper(),
                font=("Consolas", 10, "bold"),
                fg=self.text,
                bg=self.panel_bg
            )

            title.pack(
                pady=(5, 0)
            )

            canvas = tk.Canvas(
                frame,
                bg="#0d0d0d",
                highlightthickness=0
            )

            canvas.pack(
                fill=tk.BOTH,
                expand=True,
                padx=5,
                pady=5
            )

            self.canvases[name] = canvas

        # =====================================================
        # CERRAR
        # =====================================================

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close
        )

        # =====================================================
        # ACTUALIZACION
        # =====================================================

        self.root.after(
            100,
            self.process_queue
        )

    # =========================================================
    # QUEUE
    # =========================================================

    def process_queue(self):

        latest = None

        # IMPORTANTE:
        # Si el entrenamiento produce datos más rápido
        # de lo que el dashboard puede mostrar, no procesamos
        # todos los mensajes. Nos quedamos con el último.

        while True:

            try:

                latest = self.data_queue.get_nowait()

            except queue.Empty:

                break

        if latest is not None:

            self.update(latest)

        if self.running:

            self.root.after(
                100,
                self.process_queue
            )

    # =========================================================
    # ACTUALIZAR
    # =========================================================

    def update(self, stats):

        for key in self.history:

            if key in stats:

                self.history[key].append(
                    stats[key]
                )

        # -----------------------------------------------------
        # INFORMACION
        # -----------------------------------------------------

        self.labels["Rollout"].config(
            text=str(stats["rollout"])
        )

        self.labels["Mean Reward"].config(
            text=f'{stats["mean_reward"]:.1f}'
        )

        self.labels["Entropy"].config(
            text=f'{stats["entropy_mean"]:.4f}'
        )

        self.labels["PPO Ratio"].config(
            text=f'{stats["ratio"]:.4f}'
        )

        self.labels["Clip %"].config(
            text=f'{stats["clip"] * 100:.2f}'
        )

        self.labels["TD Mean"].config(
            text=f'{stats["td_mean"]:.4f}'
        )

        self.labels["TD Max"].config(
            text=f'{stats["td_max"]:.4f}'
        )

        self.labels["Adv Std"].config(
            text=f'{stats["adv_std"]:.4f}'
        )

        self.labels["Value"].config(
            text=f'{stats["value_mean"]:.2f}'
        )

        self.labels["Target"].config(
            text=f'{stats["target_mean"]:.2f}'
        )

        self.labels["Critic Loss"].config(
            text=f'{stats["loss"]:.5f}'
        )
        
        self.history["entropy_mean"].append(
            stats["entropy_mean"]
        )

        self.history["entropy_std"].append(
            stats["entropy_std"]
        )

        self.history["entropy_min"].append(
            stats["entropy_min"]
        )

        self.history["entropy_max"].append(
            stats["entropy_max"]
        )

        self.history["td_mean"].append(
            stats["td_mean"]
        )

        self.history["td_std"].append(
            stats["td_std"]
        )

        self.history["td_max"].append(
            stats["td_max"]
        )

        # -----------------------------------------------------
        # GRAFICAS
        # -----------------------------------------------------

        self.draw_reward()

        self.draw_entropy()

        self.draw_ratio()

        self.draw_clip()

        self.draw_td()

        self.draw_advantages()

        self.draw_value_target()

        self.draw_loss()

    # =========================================================
    # UTILIDAD PARA GRAFICAS
    # =========================================================

    def draw_graph(
        self,
        canvas,
        datasets,
        colors,
        min_value=None,
        max_value=None
    ):

        canvas.delete("all")

        width = canvas.winfo_width()
        height = canvas.winfo_height()

        if width < 100 or height < 80:
            return

        margin_left = 45
        margin_right = 15
        margin_top = 15
        margin_bottom = 25

        graph_width = (
            width
            - margin_left
            - margin_right
        )

        graph_height = (
            height
            - margin_top
            - margin_bottom
        )

        # -----------------------------------------------------
        # DATOS
        # -----------------------------------------------------

        all_values = []

        for data in datasets:

            all_values.extend(data)

        if not all_values:
            return

        if min_value is None:
            min_value = min(all_values)

        if max_value is None:
            max_value = max(all_values)

        if max_value == min_value:

            max_value += 1
            min_value -= 1

        # Un poco de espacio vertical

        padding = (
            max_value - min_value
        ) * 0.08

        max_value += padding
        min_value -= padding

        # -----------------------------------------------------
        # GRID
        # -----------------------------------------------------

        for i in range(5):

            y = (
                margin_top
                + i * graph_height / 4
            )

            canvas.create_line(
                margin_left,
                y,
                width - margin_right,
                y,
                fill=self.grid_color
            )

        # -----------------------------------------------------
        # LABELS Y
        # -----------------------------------------------------

        for i in range(5):

            value = (
                max_value
                - i * (
                    max_value - min_value
                ) / 4
            )

            y = (
                margin_top
                + i * graph_height / 4
            )

            canvas.create_text(
                margin_left - 5,
                y,
                text=f"{value:.2f}",
                fill="#888888",
                font=("Consolas", 8),
                anchor="e"
            )

        # -----------------------------------------------------
        # LINEAS
        # -----------------------------------------------------

        for data, color in zip(
            datasets,
            colors
        ):

            if len(data) < 2:
                continue

            points = []

            n = len(data)

            for i, value in enumerate(data):

                x = (
                    margin_left
                    + i / (n - 1)
                    * graph_width
                )

                normalized = (
                    value - min_value
                ) / (
                    max_value - min_value
                )

                y = (
                    margin_top
                    + (
                        1 - normalized
                    ) * graph_height
                )

                points.extend(
                    [x, y]
                )

            canvas.create_line(
                points,
                fill=color,
                width=2
            )

        # -----------------------------------------------------
        # ULTIMO VALOR
        # -----------------------------------------------------

        data = datasets[0]

        if len(data) > 0:

            value = data[-1]

            normalized = (
                value - min_value
            ) / (
                max_value - min_value
            )

            x = width - margin_right

            y = (
                margin_top
                + (
                    1 - normalized
                ) * graph_height
            )

            canvas.create_oval(
                x - 4,
                y - 4,
                x + 4,
                y + 4,
                fill="#ffffff",
                outline=""
            )

            canvas.create_text(
                x - 5,
                y - 10,
                text=f"{value:.4f}",
                fill="#ffffff",
                font=("Consolas", 9),
                anchor="e"
            )

    # =========================================================
    # REWARD
    # =========================================================

    def draw_reward(self):

        self.draw_graph(
            self.canvases["Mean Reward"],
            [
                self.history["mean_reward"]
            ],
            [
                self.blue
            ],
            min_value=0
        )

    # =========================================================
    # ENTROPY
    # =========================================================

    def draw_entropy(self):

        self.draw_graph(
            self.canvases["Entropy"],
            [
                self.history["entropy_mean"],
                self.history["entropy_std"],
                self.history["entropy_min"],
                self.history["entropy_max"]
            ],
            [
                self.green,
                self.yellow,
                self.blue,
                self.red
            ]
        )

    # =========================================================
    # PPO RATIO
    # =========================================================

    def draw_ratio(self):

        self.draw_graph(
            self.canvases["PPO Ratio"],
            [
                self.history["ratio"]
            ],
            [
                self.orange
            ],
            min_value=0.9,
            max_value=1.1
        )

        canvas = self.canvases["PPO Ratio"]

        width = canvas.winfo_width()

        margin_left = 45
        margin_right = 15

        # Línea ideal ratio = 1

        graph_width = (
            width
            - margin_left
            - margin_right
        )

        # 1 está exactamente al centro
        # entre 0.9 y 1.1

        x = (
            margin_left
            + graph_width * 0.5
        )

        canvas.create_line(
            x,
            15,
            x,
            canvas.winfo_height() - 25,
            fill="#555555",
            dash=(4, 4)
        )

    # =========================================================
    # CLIP
    # =========================================================

    def draw_clip(self):

        self.draw_graph(
            self.canvases["Clip Fraction"],
            [
                self.history["clip"]
            ],
            [
                self.red
            ],
            min_value=0
        )

    # =========================================================
    # TD ERROR
    # =========================================================

    def draw_td(self):

        self.draw_graph(
            self.canvases["TD Error"],
            [
                self.history["td_mean"],
                self.history["td_std"],
                self.history["td_max"]
            ],
            [
                self.green,
                self.yellow,
                self.red
            ]
        )

    # =========================================================
    # ADVANTAGES
    # =========================================================

    def draw_advantages(self):

        canvas = self.canvases["Advantages"]

        canvas.delete("all")

        width = canvas.winfo_width()
        height = canvas.winfo_height()

        if width < 100:
            return

        mean = self.history["adv_mean"]
        std = self.history["adv_std"]
        maximum = self.history["adv_max"]
        minimum = self.history["adv_min"]

        if len(mean) < 2:
            return

        # Mostrar min/max como rango
        # y la media como línea central

        all_values = list(maximum) + list(minimum)

        min_value = min(all_values)
        max_value = max(all_values)

        if max_value == min_value:

            max_value += 1
            min_value -= 1

        padding = (
            max_value - min_value
        ) * 0.1

        max_value += padding
        min_value -= padding

        margin_left = 45
        margin_right = 15
        margin_top = 15
        margin_bottom = 25

        graph_width = (
            width
            - margin_left
            - margin_right
        )

        graph_height = (
            height
            - margin_top
            - margin_bottom
        )

        def point(i, value):

            x = (
                margin_left
                + i / (len(mean) - 1)
                * graph_width
            )

            normalized = (
                value - min_value
            ) / (
                max_value - min_value
            )

            y = (
                margin_top
                + (
                    1 - normalized
                ) * graph_height
            )

            return x, y

        # Grid

        for i in range(5):

            y = (
                margin_top
                + i * graph_height / 4
            )

            canvas.create_line(
                margin_left,
                y,
                width - margin_right,
                y,
                fill=self.grid_color
            )

        # Min / Max envelope

        for i in range(len(mean) - 1):

            x1, y1 = point(
                i,
                minimum[i]
            )

            x2, y2 = point(
                i + 1,
                minimum[i + 1]
            )

            canvas.create_line(
                x1,
                y1,
                x2,
                y2,
                fill="#555555"
            )

            x1, y1 = point(
                i,
                maximum[i]
            )

            x2, y2 = point(
                i + 1,
                maximum[i + 1]
            )

            canvas.create_line(
                x1,
                y1,
                x2,
                y2,
                fill=self.red
            )

        # Mean

        points = []

        for i, value in enumerate(mean):

            x, y = point(i, value)

            points.extend([x, y])

        canvas.create_line(
            points,
            fill=self.blue,
            width=2
        )

        # Línea cero

        if min_value < 0 < max_value:

            _, y = point(
                0,
                0
            )

            canvas.create_line(
                margin_left,
                y,
                width - margin_right,
                y,
                fill="#555555",
                dash=(4, 4)
            )

    # =========================================================
    # VALUE VS TARGET
    # =========================================================

    def draw_value_target(self):

        self.draw_graph(
            self.canvases["Value vs Target"],
            [
                self.history["value_mean"],
                self.history["target_mean"]
            ],
            [
                self.blue,
                self.yellow
            ]
        )

    # =========================================================
    # CRITIC LOSS
    # =========================================================

    def draw_loss(self):

        self.draw_graph(
            self.canvases["Critic Loss"],
            [
                self.history["loss"]
            ],
            [
                self.red
            ],
            min_value=0
        )

    # =========================================================
    # MOSTRAR
    # =========================================================

    def show(self):

        self.root.mainloop()

    # =========================================================
    # CERRAR
    # =========================================================

    def close(self):

        self.running = False

        self.root.destroy()
        
    def run(self):

        self.root.after(
            200,
            self.process_queue
        )

        self.root.mainloop()