import os
import sys
from dotenv import load_dotenv
import shutil

load_dotenv()

os.environ["OMP_NUM_THREADS"] = "4"
if sys.platform == "darwin":
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

now_dir = os.getcwd()
sys.path.append(now_dir)
import multiprocessing

flag_vc = False


def printt(strr, *args):
    if len(args) == 0:
        print(strr)
    else:
        print(strr % args)


def phase_vocoder(a, b, fade_out, fade_in):
    window = torch.sqrt(fade_out * fade_in)
    fa = torch.fft.rfft(a * window)
    fb = torch.fft.rfft(b * window)
    absab = torch.abs(fa) + torch.abs(fb)
    n = a.shape[0]
    if n % 2 == 0:
        absab[1:-1] *= 2
    else:
        absab[1:] *= 2
    phia = torch.angle(fa)
    phib = torch.angle(fb)
    deltaphase = phib - phia
    deltaphase = deltaphase - 2 * np.pi * torch.floor(deltaphase / 2 / np.pi + 0.5)
    w = 2 * np.pi * torch.arange(n // 2 + 1).to(a) + deltaphase
    t = torch.arange(n).unsqueeze(-1).to(a) / n
    result = (
        a * (fade_out**2)
        + b * (fade_in**2)
        + torch.sum(absab * torch.cos(w * t + phia), -1) * window / n
    )
    return result


class Harvest(multiprocessing.Process):
    def __init__(self, inp_q, opt_q):
        multiprocessing.Process.__init__(self)
        self.inp_q = inp_q
        self.opt_q = opt_q

    def run(self):
        import numpy as np
        import pyworld

        while 1:
            idx, x, res_f0, n_cpu, ts = self.inp_q.get()
            f0, t = pyworld.harvest(
                x.astype(np.double),
                fs=16000,
                f0_ceil=1100,
                f0_floor=50,
                frame_period=10,
            )
            res_f0[idx] = f0
            if len(res_f0.keys()) >= n_cpu:
                self.opt_q.put(ts)


if __name__ == "__main__":
    import json
    import multiprocessing
    import re
    import threading
    import time
    import traceback
    from multiprocessing import Queue, cpu_count
    from queue import Empty

    import librosa
    from tools.torchgate import TorchGate
    import numpy as np
    import FreeSimpleGUI as sg
    import sounddevice as sd
    import torch
    import torch.nn.functional as F
    import torchaudio.transforms as tat

    from infer.lib import rtrvc as rvc_for_realtime
    from i18n.i18n import I18nAuto
    from configs.config import Config

    i18n = I18nAuto()
    HOSTAPI_PLACEHOLDER = "Selectionnez le type d'hote audio"
    DEVICE_PLACEHOLDER = "Selectionnez d'abord le type d'hote audio"
    LOCAL_PRESETS_DIR = os.path.join("configs", "presets_local")

    # device = rvc_for_realtime.config.device
    # device = torch.device(
    #     "cuda"
    #     if torch.cuda.is_available()
    #     else ("mps" if torch.backends.mps.is_available() else "cpu")
    # )
    current_dir = os.getcwd()
    inp_q = Queue()
    opt_q = Queue()
    n_cpu = min(cpu_count(), 8)
    for _ in range(n_cpu):
        p = Harvest(inp_q, opt_q)
        p.daemon = True
        p.start()

    class GUIConfig:
        def __init__(self) -> None:
            self.pth_path: str = ""
            self.index_path: str = ""
            self.pitch: int = 0
            self.formant=0.0
            self.sr_type: str = "sr_model"
            self.block_time: float = 0.25  # s
            self.threhold: int = -60
            self.crossfade_time: float = 0.05
            self.extra_time: float = 2.5
            self.I_noise_reduce: bool = False
            self.O_noise_reduce: bool = False
            self.use_pv: bool = False
            self.rms_mix_rate: float = 0.0
            self.index_rate: float = 0.66
            self.n_cpu: int = min(n_cpu, 4)
            self.f0method: str = "fcpe"
            self.sg_hostapi: str = ""
            self.wasapi_exclusive: bool = False
            self.sg_input_device: str = ""
            self.sg_output_device: str = ""

    class GUI:
        def __init__(self) -> None:
            self.gui_config = GUIConfig()
            self.config = Config()
            self.function = "vc"
            self.delay_time = 0
            self.hostapis = None
            self.input_devices = None
            self.output_devices = None
            self.input_devices_indices = None
            self.output_devices_indices = None
            self.stream = None
            self.update_devices()
            self.launcher()

        def hostapi_combo_values(self):
            return [HOSTAPI_PLACEHOLDER] + self.hostapis

        def list_local_presets(self):
            os.makedirs(LOCAL_PRESETS_DIR, exist_ok=True)
            return sorted(
                [
                    os.path.splitext(name)[0]
                    for name in os.listdir(LOCAL_PRESETS_DIR)
                    if name.lower().endswith(".json")
                ],
                key=str.lower,
            )

        def build_preset_path(self, preset_name):
            safe_name = re.sub(r'[<>:"/\\\\|?*]+', "_", preset_name).strip()
            return os.path.join(LOCAL_PRESETS_DIR, f"{safe_name}.json")

        def default_settings(self):
            data = {
                "pth_path": "",
                "index_path": "",
                "sg_hostapi": HOSTAPI_PLACEHOLDER,
                "sg_wasapi_exclusive": False,
                "sg_input_device": DEVICE_PLACEHOLDER,
                "sg_output_device": DEVICE_PLACEHOLDER,
                "sr_type": "sr_model",
                "threhold": -60,
                "pitch": 0,
                "formant": 0.0,
                "index_rate": 0.66,
                "rms_mix_rate": 0,
                "block_time": 0.25,
                "crossfade_length": 0.05,
                "extra_time": 2.5,
                "n_cpu": 4,
                "f0method": "rmvpe",
                "use_jit": False,
                "use_pv": False,
                "I_noise_reduce": False,
                "O_noise_reduce": False,
            }
            return self.decorate_settings(data)

        def decorate_settings(self, data):
            data["sr_model"] = data["sr_type"] == "sr_model"
            data["sr_device"] = data["sr_type"] == "sr_device"
            data["pm"] = data["f0method"] == "pm"
            data["harvest"] = data["f0method"] == "harvest"
            data["crepe"] = data["f0method"] == "crepe"
            data["rmvpe"] = data["f0method"] == "rmvpe"
            data["fcpe"] = data["f0method"] == "fcpe"
            return data

        def normalize_settings(self, data):
            settings = self.default_settings()
            settings.update(data)
            settings["index_rate"] = float(settings.get("index_rate", 0.66) or 0.66)
            settings["rms_mix_rate"] = float(settings.get("rms_mix_rate", 0) or 0)
            settings["pitch"] = float(settings.get("pitch", 0) or 0)
            settings["formant"] = float(settings.get("formant", 0.0) or 0.0)
            settings["threhold"] = float(settings.get("threhold", -60) or -60)
            settings["block_time"] = float(settings.get("block_time", 0.25) or 0.25)
            settings["crossfade_length"] = float(settings.get("crossfade_length", 0.05) or 0.05)
            settings["extra_time"] = float(settings.get("extra_time", 2.5) or 2.5)
            settings["n_cpu"] = float(settings.get("n_cpu", 4) or 4)
            settings["sg_wasapi_exclusive"] = bool(settings.get("sg_wasapi_exclusive", False))
            settings["use_pv"] = bool(settings.get("use_pv", False))
            settings["I_noise_reduce"] = bool(settings.get("I_noise_reduce", False))
            settings["O_noise_reduce"] = bool(settings.get("O_noise_reduce", False))
            if settings["sg_hostapi"] in self.hostapis:
                self.update_devices(hostapi_name=settings["sg_hostapi"])
                if settings["sg_input_device"] not in self.input_devices:
                    settings["sg_input_device"] = self.input_devices[0] if self.input_devices else DEVICE_PLACEHOLDER
                if settings["sg_output_device"] not in self.output_devices:
                    settings["sg_output_device"] = self.output_devices[0] if self.output_devices else DEVICE_PLACEHOLDER
            else:
                self.update_devices()
                settings["sg_hostapi"] = HOSTAPI_PLACEHOLDER
                settings["sg_input_device"] = DEVICE_PLACEHOLDER
                settings["sg_output_device"] = DEVICE_PLACEHOLDER
            return self.decorate_settings(settings)

        def collect_settings(self, values):
            return {
                "pth_path": values["pth_path"],
                "index_path": values["index_path"],
                "sg_hostapi": values["sg_hostapi"],
                "sg_wasapi_exclusive": values["sg_wasapi_exclusive"],
                "sg_input_device": values["sg_input_device"],
                "sg_output_device": values["sg_output_device"],
                "sr_type": ["sr_model", "sr_device"][
                    [values["sr_model"], values["sr_device"]].index(True)
                ],
                "threhold": values["threhold"],
                "pitch": values["pitch"],
                "formant": values["formant"],
                "rms_mix_rate": values["rms_mix_rate"],
                "index_rate": values["index_rate"],
                "block_time": values["block_time"],
                "crossfade_length": values["crossfade_length"],
                "extra_time": values["extra_time"],
                "n_cpu": values["n_cpu"],
                "use_jit": False,
                "use_pv": values["use_pv"],
                "I_noise_reduce": values["I_noise_reduce"],
                "O_noise_reduce": values["O_noise_reduce"],
                "f0method": ["pm", "harvest", "crepe", "rmvpe", "fcpe"][
                    [
                        values["pm"],
                        values["harvest"],
                        values["crepe"],
                        values["rmvpe"],
                        values["fcpe"],
                    ].index(True)
                ],
            }

        def apply_settings_to_window(self, data):
            self.window["pth_path"].Update(value=data["pth_path"])
            self.window["index_path"].Update(value=data["index_path"])
            self.window["sg_hostapi"].Update(values=self.hostapi_combo_values())
            self.window["sg_hostapi"].Update(value=data["sg_hostapi"])
            self.window["sg_wasapi_exclusive"].Update(value=data["sg_wasapi_exclusive"])
            self.window["sg_input_device"].Update(values=self.input_devices or [DEVICE_PLACEHOLDER])
            self.window["sg_input_device"].Update(value=data["sg_input_device"])
            self.window["sg_output_device"].Update(values=self.output_devices or [DEVICE_PLACEHOLDER])
            self.window["sg_output_device"].Update(value=data["sg_output_device"])
            self.window["sr_model"].Update(value=data["sr_model"])
            self.window["sr_device"].Update(value=data["sr_device"])
            self.window["threhold"].Update(value=data["threhold"])
            self.window["pitch"].Update(value=data["pitch"])
            self.window["formant"].Update(value=data["formant"])
            self.window["index_rate"].Update(value=data["index_rate"])
            self.window["rms_mix_rate"].Update(value=data["rms_mix_rate"])
            self.window["pm"].Update(value=data["pm"])
            self.window["harvest"].Update(value=data["harvest"])
            self.window["crepe"].Update(value=data["crepe"])
            self.window["rmvpe"].Update(value=data["rmvpe"])
            self.window["fcpe"].Update(value=data["fcpe"])
            self.window["block_time"].Update(value=data["block_time"])
            self.window["n_cpu"].Update(value=data["n_cpu"])
            self.window["crossfade_length"].Update(value=data["crossfade_length"])
            self.window["extra_time"].Update(value=data["extra_time"])
            self.window["I_noise_reduce"].Update(value=data["I_noise_reduce"])
            self.window["O_noise_reduce"].Update(value=data["O_noise_reduce"])
            self.window["use_pv"].Update(value=data["use_pv"])
            self.refresh_action_buttons()

        def current_window_values(self):
            return {
                "pth_path": self.window["pth_path"].get(),
                "index_path": self.window["index_path"].get(),
                "sg_hostapi": self.window["sg_hostapi"].get(),
                "sg_input_device": self.window["sg_input_device"].get(),
                "sg_output_device": self.window["sg_output_device"].get(),
            }

        def can_start_conversion(self, values=None):
            if values is None:
                values = self.current_window_values()
            if len((values.get("pth_path") or "").strip()) == 0:
                return False
            if len((values.get("index_path") or "").strip()) == 0:
                return False
            if values.get("sg_hostapi") not in self.hostapis:
                return False
            if values.get("sg_input_device") not in (self.input_devices or []):
                return False
            if values.get("sg_output_device") not in (self.output_devices or []):
                return False
            return True

        def refresh_action_buttons(self, values=None):
            if not hasattr(self, "window"):
                return
            running = flag_vc and self.stream is not None
            can_start = self.can_start_conversion(values)
            self.window["start_vc"].Update(disabled=running or not can_start)
            self.window["stop_vc"].Update(disabled=not running)

        def save_local_preset(self, values):
            os.makedirs(LOCAL_PRESETS_DIR, exist_ok=True)
            preset_name = values["local_preset_name"].strip()
            if not preset_name:
                sg.popup("Donne un nom de preset local")
                return
            preset_path = self.build_preset_path(preset_name)
            settings = self.collect_settings(values)
            with open(preset_path, "w", encoding="utf-8") as f:
                json.dump(settings, f, ensure_ascii=False, indent=2)
            presets = self.list_local_presets()
            self.window["local_preset_name"].Update(value=preset_name)
            self.window["local_preset_list"].Update(values=presets, value=preset_name)
            sg.popup(f"Configuration sauvegardee :\n{preset_path}")

        def load_local_preset(self, values):
            os.makedirs(LOCAL_PRESETS_DIR, exist_ok=True)
            preset_name = values["local_preset_list"] or values["local_preset_name"].strip()
            if not preset_name:
                sg.popup("Selectionne un preset local")
                return
            preset_path = self.build_preset_path(preset_name)
            if not os.path.exists(preset_path):
                sg.popup(f"Preset introuvable :\n{preset_path}")
                return
            with open(preset_path, "r", encoding="utf-8") as f:
                data = self.normalize_settings(json.load(f))
            self.apply_settings_to_window(data)
            self.window["local_preset_name"].Update(value=preset_name)
            self.window["local_preset_list"].Update(
                values=self.list_local_presets(),
                value=preset_name,
            )
            sg.popup(f"Configuration chargee :\n{preset_path}")

        def load(self):
            try:
                if not os.path.exists("configs/inuse/config.json"):
                    shutil.copy("configs/config.json", "configs/inuse/config.json")
                with open("configs/inuse/config.json", "r") as j:
                    data = self.normalize_settings(json.load(j))
            except:
                data = self.default_settings()
            return data

        def launcher(self):
            data = self.load()
            local_presets = self.list_local_presets()
            self.config.use_jit = False  # data.get("use_jit", self.config.use_jit)
            sg.theme("LightBlue3")
            layout = [
                [
                    sg.Frame(
                        title="Chargement du modele",
                        layout=[
                            [
                                sg.Input(
                                    default_text=data.get("pth_path", ""),
                                    key="pth_path",
                                ),
                                sg.FileBrowse(
                                    "Choisir le .pth",
                                    initial_folder=os.path.join(
                                        os.getcwd(), "assets/weights"
                                    ),
                                    file_types=((". pth"),),
                                ),
                            ],
                            [
                                sg.Input(
                                    default_text=data.get("index_path", ""),
                                    key="index_path",
                                ),
                                sg.FileBrowse(
                                    "Choisir le .index",
                                    initial_folder=os.path.join(os.getcwd(), "logs"),
                                    file_types=((". index"),),
                                ),
                            ],
                        ],
                    )
                ],
                [
                    sg.Frame(
                        layout=[
                            [
                                sg.Text("Type d'hote audio"),
                                sg.Combo(
                                    self.hostapi_combo_values(),
                                    key="sg_hostapi",
                                    default_value=data.get("sg_hostapi", ""),
                                    enable_events=True,
                                    size=(40, 1),
                                ),
                                sg.Checkbox(
                                    "WASAPI exclusif",
                                    key="sg_wasapi_exclusive",
                                    default=data.get("sg_wasapi_exclusive", False),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Text("Peripherique d'entree"),
                                sg.Combo(
                                    self.input_devices or [DEVICE_PLACEHOLDER],
                                    key="sg_input_device",
                                    default_value=data.get("sg_input_device", ""),
                                    enable_events=True,
                                    size=(66, 1),
                                ),
                            ],
                            [
                                sg.Text("Peripherique de sortie"),
                                sg.Combo(
                                    self.output_devices or [DEVICE_PLACEHOLDER],
                                    key="sg_output_device",
                                    default_value=data.get("sg_output_device", ""),
                                    enable_events=True,
                                    size=(66, 1),
                                ),
                            ],
                            [
                                sg.Button("Recharger les peripheriques", key="reload_devices"),
                                sg.Radio(
                                    "Frequence du modele",
                                    "sr_type",
                                    key="sr_model",
                                    default=data.get("sr_model", True),
                                    enable_events=True,
                                ),
                                sg.Radio(
                                    "Frequence du peripherique",
                                    "sr_type",
                                    key="sr_device",
                                    default=data.get("sr_device", False),
                                    enable_events=True,
                                ),
                                sg.Text("Frequence :"),
                                sg.Text("", key="sr_stream"),
                            ],
                        ],
                        title="Peripheriques audio",
                    )
                ],
                [
                    sg.Frame(
                        layout=[
                            [
                                sg.Text("Seuil de reponse"),
                                sg.Slider(
                                    range=(-60, 0),
                                    key="threhold",
                                    resolution=1,
                                    orientation="h",
                                    default_value=data.get("threhold", -60),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Text("Reglage de hauteur"),
                                sg.Slider(
                                    range=(-16, 16),
                                    key="pitch",
                                    resolution=1,
                                    orientation="h",
                                    default_value=data.get("pitch", 0),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Text("Facteur de timbre / formant"),
                                sg.Slider(
                                    range=(-2, 2),
                                    key="formant",
                                    resolution=0.05,
                                    orientation="h",
                                    default_value=data.get("formant", 0.0),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Text("Poids de l'index"),
                                sg.Slider(
                                    range=(0.0, 1.0),
                                    key="index_rate",
                                    resolution=0.01,
                                    orientation="h",
                                    default_value=data.get("index_rate", 0.66),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Text("Mix RMS"),
                                sg.Slider(
                                    range=(0.0, 1.0),
                                    key="rms_mix_rate",
                                    resolution=0.01,
                                    orientation="h",
                                    default_value=data.get("rms_mix_rate", 0),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Text("Algorithme F0"),
                                sg.Radio(
                                    "pm",
                                    "f0method",
                                    key="pm",
                                    default=data.get("pm", False),
                                    enable_events=True,
                                ),
                                sg.Radio(
                                    "harvest",
                                    "f0method",
                                    key="harvest",
                                    default=data.get("harvest", False),
                                    enable_events=True,
                                ),
                                sg.Radio(
                                    "crepe",
                                    "f0method",
                                    key="crepe",
                                    default=data.get("crepe", False),
                                    enable_events=True,
                                ),
                                sg.Radio(
                                    "rmvpe",
                                    "f0method",
                                    key="rmvpe",
                                    default=data.get("rmvpe", False),
                                    enable_events=True,
                                ),
                                sg.Radio(
                                    "fcpe",
                                    "f0method",
                                    key="fcpe",
                                    default=data.get("fcpe", True),
                                    enable_events=True,
                                ),
                            ],
                        ],
                        title="Reglages generaux",
                    ),
                    sg.Frame(
                        layout=[
                            [
                                sg.Text("Taille de bloc"),
                                sg.Slider(
                                    range=(0.02, 1.5),
                                    key="block_time",
                                    resolution=0.01,
                                    orientation="h",
                                    default_value=data.get("block_time", 0.25),
                                    enable_events=True,
                                ),
                            ],
                            # [
                            #     sg.Text("设备延迟"),
                            #     sg.Slider(
                            #         range=(0, 1),
                            #         key="device_latency",
                            #         resolution=0.001,
                            #         orientation="h",
                            #         default_value=data.get("device_latency", 0.1),
                            #         enable_events=True,
                            #     ),
                            # ],
                            [
                                sg.Text("Nombre de processus harvest"),
                                sg.Slider(
                                    range=(1, n_cpu),
                                    key="n_cpu",
                                    resolution=1,
                                    orientation="h",
                                    default_value=data.get(
                                        "n_cpu", min(self.gui_config.n_cpu, n_cpu)
                                    ),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Text("Longueur du fondu"),
                                sg.Slider(
                                    range=(0.01, 0.15),
                                    key="crossfade_length",
                                    resolution=0.01,
                                    orientation="h",
                                    default_value=data.get("crossfade_length", 0.05),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Text("Marge de traitement"),
                                sg.Slider(
                                    range=(0.05, 5.00),
                                    key="extra_time",
                                    resolution=0.01,
                                    orientation="h",
                                    default_value=data.get("extra_time", 2.5),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Checkbox(
                                    "Reduction de bruit entree",
                                    key="I_noise_reduce",
                                    enable_events=True,
                                ),
                                sg.Checkbox(
                                    "Reduction de bruit sortie",
                                    key="O_noise_reduce",
                                    enable_events=True,
                                ),
                                sg.Checkbox(
                                    "Activer le vocodeur de phase",
                                    key="use_pv",
                                    default=data.get("use_pv", False),
                                    enable_events=True,
                                ),
                                # sg.Checkbox(
                                #     "JIT加速",
                                #     default=self.config.use_jit,
                                #     key="use_jit",
                                #     enable_events=False,
                                # ),
                            ],
                            # [sg.Text("注：首次使用JIT加速时，会出现卡顿，\n      并伴随一些噪音，但这是正常现象！")],
                        ],
                        title="Reglages de performance",
                    ),
                ],
                [
                    sg.Frame(
                        title="Presets locaux",
                        layout=[
                            [
                                sg.Text("Nom du preset"),
                                sg.Input(
                                    default_text=local_presets[0] if local_presets else "",
                                    key="local_preset_name",
                                    size=(28, 1),
                                ),
                                sg.Text("Presets existants"),
                                sg.Combo(
                                    local_presets,
                                    key="local_preset_list",
                                    default_value=local_presets[0] if local_presets else "",
                                    enable_events=True,
                                    size=(28, 1),
                                ),
                                sg.Button("Sauvegarder la config", key="save_local_preset"),
                                sg.Button("Charger la config", key="load_local_preset"),
                            ],
                        ],
                    )
                ],
                [
                    sg.Button("Demarrer la conversion", key="start_vc"),
                    sg.Button("Arreter la conversion", key="stop_vc"),
                    sg.Radio(
                        "Ecoute directe",
                        "function",
                        key="im",
                        default=False,
                        enable_events=True,
                    ),
                    sg.Radio(
                        "Sortie convertie",
                        "function",
                        key="vc",
                        default=True,
                        enable_events=True,
                    ),
                    sg.Text("Latence algo (ms) :"),
                    sg.Text("0", key="delay_time"),
                    sg.Text("Temps d'inference (ms) :"),
                    sg.Text("0", key="infer_time"),
                ],
            ]
            self.window = sg.Window(
                "RVC - GUI",
                layout=layout,
                finalize=True,
                resizable=True,
                size=(1700, 760),
            )
            self.refresh_action_buttons()
            self.event_handler()

        def event_handler(self):
            global flag_vc
            while True:
                event, values = self.window.read()
                if event == sg.WINDOW_CLOSED:
                    self.stop_stream()
                    exit()
                if event == "reload_devices" or event == "sg_hostapi":
                    self.gui_config.sg_hostapi = values["sg_hostapi"]
                    self.update_devices(hostapi_name=values["sg_hostapi"])
                    if self.gui_config.sg_hostapi not in self.hostapis:
                        self.gui_config.sg_hostapi = HOSTAPI_PLACEHOLDER
                    self.window["sg_hostapi"].Update(values=self.hostapi_combo_values())
                    self.window["sg_hostapi"].Update(value=self.gui_config.sg_hostapi)
                    if len(self.input_devices) == 0:
                        self.gui_config.sg_input_device = DEVICE_PLACEHOLDER
                    elif self.gui_config.sg_input_device not in self.input_devices:
                        self.gui_config.sg_input_device = self.input_devices[0]
                    self.window["sg_input_device"].Update(
                        values=self.input_devices or [DEVICE_PLACEHOLDER]
                    )
                    self.window["sg_input_device"].Update(
                        value=self.gui_config.sg_input_device
                    )
                    if len(self.output_devices) == 0:
                        self.gui_config.sg_output_device = DEVICE_PLACEHOLDER
                    elif self.gui_config.sg_output_device not in self.output_devices:
                        self.gui_config.sg_output_device = self.output_devices[0]
                    self.window["sg_output_device"].Update(
                        values=self.output_devices or [DEVICE_PLACEHOLDER]
                    )
                    self.window["sg_output_device"].Update(
                        value=self.gui_config.sg_output_device
                    )
                    self.refresh_action_buttons()
                if event == "local_preset_list" and values["local_preset_list"]:
                    self.window["local_preset_name"].Update(value=values["local_preset_list"])
                    self.refresh_action_buttons(values)
                if event == "save_local_preset":
                    self.save_local_preset(values)
                    self.refresh_action_buttons(values)
                if event == "load_local_preset":
                    self.load_local_preset(values)
                    self.refresh_action_buttons()
                if event == "start_vc" and not flag_vc:
                    if self.set_values(values) == True:
                        printt("cuda_is_available: %s", torch.cuda.is_available())
                        self.start_vc()
                        settings = {
                            "pth_path": values["pth_path"],
                            "index_path": values["index_path"],
                            "sg_hostapi": values["sg_hostapi"],
                            "sg_wasapi_exclusive": values["sg_wasapi_exclusive"],
                            "sg_input_device": values["sg_input_device"],
                            "sg_output_device": values["sg_output_device"],
                            "sr_type": ["sr_model", "sr_device"][
                                [
                                    values["sr_model"],
                                    values["sr_device"],
                                ].index(True)
                            ],
                            "threhold": values["threhold"],
                            "pitch": values["pitch"],
                            "rms_mix_rate": values["rms_mix_rate"],
                            "index_rate": values["index_rate"],
                            # "device_latency": values["device_latency"],
                            "block_time": values["block_time"],
                            "crossfade_length": values["crossfade_length"],
                            "extra_time": values["extra_time"],
                            "n_cpu": values["n_cpu"],
                            # "use_jit": values["use_jit"],
                            "use_jit": False,
                            "use_pv": values["use_pv"],
                            "f0method": ["pm", "harvest", "crepe", "rmvpe", "fcpe"][
                                [
                                    values["pm"],
                                    values["harvest"],
                                    values["crepe"],
                                    values["rmvpe"],
                                    values["fcpe"],
                                ].index(True)
                            ],
                        }
                        with open("configs/inuse/config.json", "w") as j:
                            json.dump(settings, j)
                        if self.stream is not None:
                            self.delay_time = (
                                self.stream.latency[-1]
                                + values["block_time"]
                                + values["crossfade_length"]
                                + 0.01
                            )
                        if values["I_noise_reduce"]:
                            self.delay_time += min(values["crossfade_length"], 0.04)
                        self.window["sr_stream"].update(self.gui_config.samplerate)
                        self.window["delay_time"].update(
                            int(np.round(self.delay_time * 1000))
                        )
                        self.refresh_action_buttons(values)
                # Parameter hot update
                if event == "threhold":
                    self.gui_config.threhold = values["threhold"]
                elif event == "pitch":
                    self.gui_config.pitch = values["pitch"]
                    if hasattr(self, "rvc"):
                        self.rvc.change_key(values["pitch"])
                elif event == "formant":
                    self.gui_config.formant = values["formant"]
                    if hasattr(self, "rvc"):
                        self.rvc.change_formant(values["formant"])
                elif event == "index_rate":
                    self.gui_config.index_rate = values["index_rate"]
                    if hasattr(self, "rvc"):
                        self.rvc.change_index_rate(values["index_rate"])
                elif event == "rms_mix_rate":
                    self.gui_config.rms_mix_rate = values["rms_mix_rate"]
                elif event in ["pm", "harvest", "crepe", "rmvpe", "fcpe"]:
                    self.gui_config.f0method = event
                elif event == "I_noise_reduce":
                    self.gui_config.I_noise_reduce = values["I_noise_reduce"]
                    if self.stream is not None:
                        self.delay_time += (
                            1 if values["I_noise_reduce"] else -1
                        ) * min(values["crossfade_length"], 0.04)
                        self.window["delay_time"].update(
                            int(np.round(self.delay_time * 1000))
                        )
                elif event == "O_noise_reduce":
                    self.gui_config.O_noise_reduce = values["O_noise_reduce"]
                elif event == "use_pv":
                    self.gui_config.use_pv = values["use_pv"]
                elif event in ["vc", "im"]:
                    self.function = event
                elif event == "stop_vc" or event != "start_vc":
                    # Other parameters do not support hot update
                    self.stop_stream()
                    self.refresh_action_buttons(values)

        def set_values(self, values):
            if len(values["pth_path"].strip()) == 0:
                sg.popup("Choisis un fichier .pth")
                return False
            if len(values["index_path"].strip()) == 0:
                sg.popup("Choisis un fichier .index")
                return False
            pattern = re.compile("[^\x00-\x7F]+")
            if pattern.findall(values["pth_path"]):
                sg.popup("Le chemin du .pth ne doit pas contenir de caracteres non ASCII")
                return False
            if pattern.findall(values["index_path"]):
                sg.popup("Le chemin du .index ne doit pas contenir de caracteres non ASCII")
                return False
            if values["sg_hostapi"] not in self.hostapis:
                sg.popup("Selectionne d'abord le type d'hote audio")
                return False
            if (
                values["sg_input_device"] not in self.input_devices
                or values["sg_output_device"] not in self.output_devices
            ):
                sg.popup("Selectionne des peripheriques audio valides")
                return False
            self.set_devices(values["sg_input_device"], values["sg_output_device"])
            self.config.use_jit = False  # values["use_jit"]
            # self.device_latency = values["device_latency"]
            self.gui_config.sg_hostapi = values["sg_hostapi"]
            self.gui_config.sg_wasapi_exclusive = values["sg_wasapi_exclusive"]
            self.gui_config.sg_input_device = values["sg_input_device"]
            self.gui_config.sg_output_device = values["sg_output_device"]
            self.gui_config.pth_path = values["pth_path"]
            self.gui_config.index_path = values["index_path"]
            self.gui_config.sr_type = ["sr_model", "sr_device"][
                [
                    values["sr_model"],
                    values["sr_device"],
                ].index(True)
            ]
            self.gui_config.threhold = values["threhold"]
            self.gui_config.pitch = values["pitch"]
            self.gui_config.formant = values["formant"]
            self.gui_config.block_time = values["block_time"]
            self.gui_config.crossfade_time = values["crossfade_length"]
            self.gui_config.extra_time = values["extra_time"]
            self.gui_config.I_noise_reduce = values["I_noise_reduce"]
            self.gui_config.O_noise_reduce = values["O_noise_reduce"]
            self.gui_config.use_pv = values["use_pv"]
            self.gui_config.rms_mix_rate = values["rms_mix_rate"]
            self.gui_config.index_rate = values["index_rate"]
            self.gui_config.n_cpu = values["n_cpu"]
            self.gui_config.f0method = ["pm", "harvest", "crepe", "rmvpe", "fcpe"][
                [
                    values["pm"],
                    values["harvest"],
                    values["crepe"],
                    values["rmvpe"],
                    values["fcpe"],
                ].index(True)
            ]
            return True

        def start_vc(self):
            torch.cuda.empty_cache()
            self.rvc = rvc_for_realtime.RVC(
                self.gui_config.pitch,
                self.gui_config.formant,
                self.gui_config.pth_path,
                self.gui_config.index_path,
                self.gui_config.index_rate,
                self.gui_config.n_cpu,
                inp_q,
                opt_q,
                self.config,
                self.rvc if hasattr(self, "rvc") else None,
            )
            if not getattr(self.rvc, "init_ok", False) or not hasattr(self.rvc, "tgt_sr"):
                error_text = getattr(self.rvc, "init_error", "").strip()
                if not error_text:
                    error_text = "Initialisation RVC echouee."
                sg.popup_scrolled(
                    "Echec du demarrage RVC",
                    error_text,
                    title="Erreur RVC",
                    size=(120, 30),
                )
                return
            preferred_samplerate = (
                self.rvc.tgt_sr
                if self.gui_config.sr_type == "sr_model"
                else self.get_device_samplerate()
            )
            self.gui_config.samplerate = self.resolve_stream_samplerate(
                preferred_samplerate
            )
            self.gui_config.channels = self.get_device_channels()
            self.zc = self.gui_config.samplerate // 100
            self.block_frame = (
                int(
                    np.round(
                        self.gui_config.block_time
                        * self.gui_config.samplerate
                        / self.zc
                    )
                )
                * self.zc
            )
            self.block_frame_16k = 160 * self.block_frame // self.zc
            self.crossfade_frame = (
                int(
                    np.round(
                        self.gui_config.crossfade_time
                        * self.gui_config.samplerate
                        / self.zc
                    )
                )
                * self.zc
            )
            self.sola_buffer_frame = min(self.crossfade_frame, 4 * self.zc)
            self.sola_search_frame = self.zc
            self.extra_frame = (
                int(
                    np.round(
                        self.gui_config.extra_time
                        * self.gui_config.samplerate
                        / self.zc
                    )
                )
                * self.zc
            )
            self.input_wav: torch.Tensor = torch.zeros(
                self.extra_frame
                + self.crossfade_frame
                + self.sola_search_frame
                + self.block_frame,
                device=self.config.device,
                dtype=torch.float32,
            )
            self.input_wav_denoise: torch.Tensor = self.input_wav.clone()
            self.input_wav_res: torch.Tensor = torch.zeros(
                160 * self.input_wav.shape[0] // self.zc,
                device=self.config.device,
                dtype=torch.float32,
            )
            self.rms_buffer: np.ndarray = np.zeros(4 * self.zc, dtype="float32")
            self.sola_buffer: torch.Tensor = torch.zeros(
                self.sola_buffer_frame, device=self.config.device, dtype=torch.float32
            )
            self.nr_buffer: torch.Tensor = self.sola_buffer.clone()
            self.output_buffer: torch.Tensor = self.input_wav.clone()
            self.skip_head = self.extra_frame // self.zc
            self.return_length = (
                self.block_frame + self.sola_buffer_frame + self.sola_search_frame
            ) // self.zc
            self.fade_in_window: torch.Tensor = (
                torch.sin(
                    0.5
                    * np.pi
                    * torch.linspace(
                        0.0,
                        1.0,
                        steps=self.sola_buffer_frame,
                        device=self.config.device,
                        dtype=torch.float32,
                    )
                )
                ** 2
            )
            self.fade_out_window: torch.Tensor = 1 - self.fade_in_window
            self.resampler = tat.Resample(
                orig_freq=self.gui_config.samplerate,
                new_freq=16000,
                dtype=torch.float32,
            ).to(self.config.device)
            if self.rvc.tgt_sr != self.gui_config.samplerate:
                self.resampler2 = tat.Resample(
                    orig_freq=self.rvc.tgt_sr,
                    new_freq=self.gui_config.samplerate,
                    dtype=torch.float32,
                ).to(self.config.device)
            else:
                self.resampler2 = None
            self.tg = TorchGate(
                sr=self.gui_config.samplerate, n_fft=4 * self.zc, prop_decrease=0.9
            ).to(self.config.device)
            self.start_stream()

        def start_stream(self):
            global flag_vc
            if not flag_vc:
                flag_vc = True
                try:
                    if (
                        "WASAPI" in self.gui_config.sg_hostapi
                        and self.gui_config.sg_wasapi_exclusive
                    ):
                        extra_settings = sd.WasapiSettings(exclusive=True)
                    else:
                        extra_settings = None
                    self.stream = sd.Stream(
                        callback=self.audio_callback,
                        blocksize=self.block_frame,
                        samplerate=self.gui_config.samplerate,
                        channels=self.gui_config.channels,
                        dtype="float32",
                        extra_settings=extra_settings,
                    )
                    self.stream.start()
                    self.refresh_action_buttons()
                except Exception:
                    flag_vc = False
                    if self.stream is not None:
                        try:
                            self.stream.abort()
                            self.stream.close()
                        except Exception:
                            pass
                        self.stream = None
                    sg.popup_scrolled(
                        "Echec du demarrage du flux audio",
                        traceback.format_exc(),
                        title="Erreur audio",
                        size=(120, 30),
                    )
                    self.refresh_action_buttons()

        def stop_stream(self):
            global flag_vc
            if flag_vc:
                flag_vc = False
                if self.stream is not None:
                    self.stream.abort()
                    self.stream.close()
                    self.stream = None
                self.refresh_action_buttons()

        def audio_callback(
            self, indata: np.ndarray, outdata: np.ndarray, frames, times, status
        ):
            """
            音频处理
            """
            global flag_vc
            start_time = time.perf_counter()
            indata = librosa.to_mono(indata.T)
            if self.gui_config.threhold > -60:
                indata = np.append(self.rms_buffer, indata)
                rms = librosa.feature.rms(
                    y=indata, frame_length=4 * self.zc, hop_length=self.zc
                )[:, 2:]
                self.rms_buffer[:] = indata[-4 * self.zc :]
                indata = indata[2 * self.zc - self.zc // 2 :]
                db_threhold = (
                    librosa.amplitude_to_db(rms, ref=1.0)[0] < self.gui_config.threhold
                )
                for i in range(db_threhold.shape[0]):
                    if db_threhold[i]:
                        indata[i * self.zc : (i + 1) * self.zc] = 0
                indata = indata[self.zc // 2 :]
            if self.function == "im":
                direct_out = (
                    torch.from_numpy(indata)
                    .to(self.config.device, dtype=torch.float32)
                    .repeat(self.gui_config.channels, 1)
                    .t()
                    .cpu()
                    .numpy()
                )
                outdata[:] = direct_out
                total_time = time.perf_counter() - start_time
                if flag_vc:
                    self.window["infer_time"].update(int(total_time * 1000))
                return
            self.input_wav[: -self.block_frame] = self.input_wav[
                self.block_frame :
            ].clone()
            self.input_wav[-indata.shape[0] :] = torch.from_numpy(indata).to(
                self.config.device
            )
            self.input_wav_res[: -self.block_frame_16k] = self.input_wav_res[
                self.block_frame_16k :
            ].clone()
            # input noise reduction and resampling
            if self.gui_config.I_noise_reduce:
                self.input_wav_denoise[: -self.block_frame] = self.input_wav_denoise[
                    self.block_frame :
                ].clone()
                input_wav = self.input_wav[-self.sola_buffer_frame - self.block_frame :]
                input_wav = self.tg(
                    input_wav.unsqueeze(0), self.input_wav.unsqueeze(0)
                ).squeeze(0)
                input_wav[: self.sola_buffer_frame] *= self.fade_in_window
                input_wav[: self.sola_buffer_frame] += (
                    self.nr_buffer * self.fade_out_window
                )
                self.input_wav_denoise[-self.block_frame :] = input_wav[
                    : self.block_frame
                ]
                self.nr_buffer[:] = input_wav[self.block_frame :]
                self.input_wav_res[-self.block_frame_16k - 160 :] = self.resampler(
                    self.input_wav_denoise[-self.block_frame - 2 * self.zc :]
                )[160:]
            else:
                self.input_wav_res[-160 * (indata.shape[0] // self.zc + 1) :] = (
                    self.resampler(self.input_wav[-indata.shape[0] - 2 * self.zc :])[
                        160:
                    ]
                )
            # infer
            if self.function == "vc":
                infer_wav = self.rvc.infer(
                    self.input_wav_res,
                    self.block_frame_16k,
                    self.skip_head,
                    self.return_length,
                    self.gui_config.f0method,
                )
                if self.resampler2 is not None:
                    infer_wav = self.resampler2(infer_wav)
            elif self.gui_config.I_noise_reduce:
                infer_wav = self.input_wav_denoise[self.extra_frame :].clone()
            else:
                infer_wav = self.input_wav[self.extra_frame :].clone()
            # output noise reduction
            if self.gui_config.O_noise_reduce and self.function == "vc":
                self.output_buffer[: -self.block_frame] = self.output_buffer[
                    self.block_frame :
                ].clone()
                self.output_buffer[-self.block_frame :] = infer_wav[-self.block_frame :]
                infer_wav = self.tg(
                    infer_wav.unsqueeze(0), self.output_buffer.unsqueeze(0)
                ).squeeze(0)
            # volume envelop mixing
            if self.gui_config.rms_mix_rate < 1 and self.function == "vc":
                if self.gui_config.I_noise_reduce:
                    input_wav = self.input_wav_denoise[self.extra_frame :]
                else:
                    input_wav = self.input_wav[self.extra_frame :]
                rms1 = librosa.feature.rms(
                    y=input_wav[: infer_wav.shape[0]].cpu().numpy(),
                    frame_length=4 * self.zc,
                    hop_length=self.zc,
                )
                rms1 = torch.from_numpy(rms1).to(self.config.device)
                rms1 = F.interpolate(
                    rms1.unsqueeze(0),
                    size=infer_wav.shape[0] + 1,
                    mode="linear",
                    align_corners=True,
                )[0, 0, :-1]
                rms2 = librosa.feature.rms(
                    y=infer_wav[:].cpu().numpy(),
                    frame_length=4 * self.zc,
                    hop_length=self.zc,
                )
                rms2 = torch.from_numpy(rms2).to(self.config.device)
                rms2 = F.interpolate(
                    rms2.unsqueeze(0),
                    size=infer_wav.shape[0] + 1,
                    mode="linear",
                    align_corners=True,
                )[0, 0, :-1]
                rms2 = torch.max(rms2, torch.zeros_like(rms2) + 1e-3)
                infer_wav *= torch.pow(
                    rms1 / rms2, torch.tensor(1 - self.gui_config.rms_mix_rate)
                )
            # SOLA algorithm from https://github.com/yxlllc/DDSP-SVC
            conv_input = infer_wav[
                None, None, : self.sola_buffer_frame + self.sola_search_frame
            ]
            cor_nom = F.conv1d(conv_input, self.sola_buffer[None, None, :])
            cor_den = torch.sqrt(
                F.conv1d(
                    conv_input**2,
                    torch.ones(1, 1, self.sola_buffer_frame, device=self.config.device),
                )
                + 1e-8
            )
            if sys.platform == "darwin":
                _, sola_offset = torch.max(cor_nom[0, 0] / cor_den[0, 0])
                sola_offset = sola_offset.item()
            else:
                sola_offset = torch.argmax(cor_nom[0, 0] / cor_den[0, 0])
            printt("sola_offset = %d", int(sola_offset))
            infer_wav = infer_wav[sola_offset:]
            if "privateuseone" in str(self.config.device) or not self.gui_config.use_pv:
                infer_wav[: self.sola_buffer_frame] *= self.fade_in_window
                infer_wav[: self.sola_buffer_frame] += (
                    self.sola_buffer * self.fade_out_window
                )
            else:
                infer_wav[: self.sola_buffer_frame] = phase_vocoder(
                    self.sola_buffer,
                    infer_wav[: self.sola_buffer_frame],
                    self.fade_out_window,
                    self.fade_in_window,
                )
            self.sola_buffer[:] = infer_wav[
                self.block_frame : self.block_frame + self.sola_buffer_frame
            ]
            outdata[:] = (
                infer_wav[: self.block_frame]
                .repeat(self.gui_config.channels, 1)
                .t()
                .cpu()
                .numpy()
            )
            total_time = time.perf_counter() - start_time
            if flag_vc:
                self.window["infer_time"].update(int(total_time * 1000))
            printt("Infer time: %.2f", total_time)

        def update_devices(self, hostapi_name=None):
            """??????"""
            global flag_vc
            flag_vc = False
            sd._terminate()
            sd._initialize()
            devices = sd.query_devices()
            hostapis = sd.query_hostapis()
            for hostapi in hostapis:
                for device_idx in hostapi["devices"]:
                    devices[device_idx]["hostapi_name"] = hostapi["name"]
            self.hostapis = [hostapi["name"] for hostapi in hostapis]
            if hostapi_name not in self.hostapis:
                self.input_devices = []
                self.output_devices = []
                self.input_devices_indices = []
                self.output_devices_indices = []
                return
            input_pairs = sorted(
                [
                    (d["name"], d["index"] if "index" in d else d["name"])
                    for d in devices
                    if d["max_input_channels"] > 0 and d["hostapi_name"] == hostapi_name
                ],
                key=lambda item: item[0].lower(),
            )
            output_pairs = sorted(
                [
                    (d["name"], d["index"] if "index" in d else d["name"])
                    for d in devices
                    if d["max_output_channels"] > 0 and d["hostapi_name"] == hostapi_name
                ],
                key=lambda item: item[0].lower(),
            )
            self.input_devices = [name for name, _ in input_pairs]
            self.output_devices = [name for name, _ in output_pairs]
            self.input_devices_indices = [index for _, index in input_pairs]
            self.output_devices_indices = [index for _, index in output_pairs]

        def set_devices(self, input_device, output_device):
            """设置输出设备"""
            sd.default.device[0] = self.input_devices_indices[
                self.input_devices.index(input_device)
            ]
            sd.default.device[1] = self.output_devices_indices[
                self.output_devices.index(output_device)
            ]
            printt("Input device: %s:%s", str(sd.default.device[0]), input_device)
            printt("Output device: %s:%s", str(sd.default.device[1]), output_device)

        def get_device_samplerate(self):
            return int(
                sd.query_devices(device=sd.default.device[0])["default_samplerate"]
            )

        def get_output_device_samplerate(self):
            return int(
                sd.query_devices(device=sd.default.device[1])["default_samplerate"]
            )

        def supports_stream_samplerate(self, samplerate):
            try:
                sd.check_input_settings(
                    device=sd.default.device[0],
                    samplerate=samplerate,
                    channels=self.get_device_channels(),
                    dtype="float32",
                )
                sd.check_output_settings(
                    device=sd.default.device[1],
                    samplerate=samplerate,
                    channels=self.get_device_channels(),
                    dtype="float32",
                )
                return True
            except Exception:
                return False

        def resolve_stream_samplerate(self, preferred_samplerate):
            candidates = []
            for rate in [
                int(preferred_samplerate),
                self.get_device_samplerate(),
                self.get_output_device_samplerate(),
                48000,
                44100,
                40000,
                32000,
                16000,
            ]:
                if rate not in candidates:
                    candidates.append(rate)
            for rate in candidates:
                if self.supports_stream_samplerate(rate):
                    if rate != int(preferred_samplerate):
                        printt(
                            "Samplerate %s Hz unsupported by selected devices, falling back to %s Hz",
                            str(int(preferred_samplerate)),
                            str(rate),
                        )
                    return rate
            raise RuntimeError(
                "Aucune frequence compatible trouvee pour le couple entree/sortie selectionne."
            )

        def get_device_channels(self):
            max_input_channels = sd.query_devices(device=sd.default.device[0])[
                "max_input_channels"
            ]
            max_output_channels = sd.query_devices(device=sd.default.device[1])[
                "max_output_channels"
            ]
            return min(max_input_channels, max_output_channels, 2)

    gui = GUI()
