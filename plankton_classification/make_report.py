"""Генерация PDF-отчёта по экспериментам классификации планктона."""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import (
    ARTIFACTS,
    CLASSES,
    CNN_BASE,
    FIGURES_DIR,
    IMAGE_SIZE,
    MAX_EPOCHS,
    RESULTS_DIR,
    ROOT,
    SEED,
    TEST_PER_CLASS,
    TRAIN_PER_CLASS,
    VAL_PER_CLASS,
)

GITHUB_URL = "https://github.com/13Kuji/plankton_classification"

_MPL_TTF = (
    Path(__file__).resolve().parent.parent
    / ".venv"
    / "lib"
    / "python3.14"
    / "site-packages"
    / "matplotlib"
    / "mpl-data"
    / "fonts"
    / "ttf"
)
pdfmetrics.registerFont(TTFont("DejaVu", str(_MPL_TTF / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(_MPL_TTF / "DejaVuSans-Bold.ttf")))

SS = getSampleStyleSheet()
H1 = ParagraphStyle(
    "H1b", parent=SS["Title"], fontName="DejaVu-Bold", fontSize=18, leading=24, spaceAfter=10
)
H2 = ParagraphStyle(
    "H2b",
    parent=SS["Heading2"],
    fontName="DejaVu-Bold",
    fontSize=13,
    leading=18,
    spaceBefore=8,
    spaceAfter=6,
    textColor=colors.HexColor("#1a4b8c"),
)
H3 = ParagraphStyle(
    "H3b",
    parent=SS["Heading3"],
    fontName="DejaVu-Bold",
    fontSize=11.5,
    leading=15,
    spaceBefore=6,
    spaceAfter=4,
)
BODY = ParagraphStyle(
    "Body", parent=SS["BodyText"], fontName="DejaVu", fontSize=10, leading=14, spaceAfter=6
)
CAPT = ParagraphStyle(
    "Cap",
    parent=SS["BodyText"],
    fontName="DejaVu",
    fontSize=8.5,
    leading=11,
    textColor=colors.HexColor("#444444"),
    spaceAfter=8,
)
SMALL = ParagraphStyle(
    "Small", parent=SS["BodyText"], fontName="DejaVu", fontSize=8, leading=11
)
SMALL_HEADER = ParagraphStyle(
    "SmallHeader",
    parent=SS["BodyText"],
    fontName="DejaVu-Bold",
    fontSize=8,
    leading=11,
    textColor=colors.white,
)


def load_results() -> dict[str, dict]:
    results = {}
    for path in sorted(RESULTS_DIR.glob("*.json")):
        results[path.stem] = json.loads(path.read_text())
    return results


def fmt(x: float) -> str:
    return f"{x:.3f}"


def table(data, col_widths=None):
    styled = []
    for i, row in enumerate(data):
        style = SMALL_HEADER if i == 0 else SMALL
        styled.append([Paragraph(str(cell), style) for cell in row])
    t = Table(styled, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a4b8c")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "DejaVu-Bold"),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f7f9fc")),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b0b8c4")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return t


def add_image(story, path: Path, width=16 * cm, caption: str | None = None):
    if path.exists():
        story.append(Image(str(path), width=width, height=width * 0.62))
        if caption:
            story.append(Paragraph(caption, CAPT))


def worst_classes(result: dict, k: int = 3) -> list[tuple[str, float]]:
    items = [(name, vals["f1"]) for name, vals in result["test"]["per_class"].items()]
    items.sort(key=lambda x: x[1])
    return items[:k]


def top_confusions(result: dict, k: int = 5) -> list[tuple[str, str, int]]:
    cm = result["test"]["confusion_matrix"]
    pairs = []
    for i, row in enumerate(cm):
        for j, val in enumerate(row):
            if i != j and val > 0:
                pairs.append((CLASSES[i], CLASSES[j], val))
    pairs.sort(key=lambda x: x[2], reverse=True)
    return pairs[:k]


def overfitting_note(result: dict) -> str:
    hist = result["history"]
    best = result["best_epoch"] - 1
    train_acc = hist["train_acc"][best]
    val_acc = hist["val_acc"][best]
    gap = train_acc - val_acc
    last_train = hist["train_loss"][-1]
    last_val = hist["val_loss"][-1]
    val_loss_best = hist["val_loss"][best]
    val_worsened = last_val > val_loss_best + 0.12
    if gap > 0.12 or (val_worsened and gap > 0.04):
        level = "на графиках видно переобучение"
    elif gap > 0.05 or val_worsened:
        level = "после лучшей эпохи качество на validation стало менее устойчивым"
    else:
        level = "сильного переобучения нет"
    return (
        f"{level}. На лучшей эпохе accuracy train/val = {train_acc:.3f}/{val_acc:.3f}, "
        f"к концу обучения loss train/val = {last_train:.3f}/{last_val:.3f}."
    )


def build_conclusions(results: dict[str, dict], summary: dict) -> list[str]:
    cnn_best = results[summary["best_cnn"]]
    cnn_no = results["cnn_no_aug"]
    cnn_aug = results["cnn_aug_relu_bs32"]
    resnets = [
        results["resnet_fc"],
        results["resnet_layer4"],
        results["resnet_layer3_4"],
        results["resnet_full"],
    ]
    best_resnet = max(resnets, key=lambda r: r["test"]["f1_macro"])
    all_runs = [cnn_best] + resnets
    best_overall = max(all_runs, key=lambda r: r["test"]["f1_macro"])
    worst = worst_classes(best_overall)
    conf = top_confusions(best_overall)

    act_runs = [
        results["cnn_aug_relu_bs32"],
        results["cnn_aug_leaky_bs32"],
        results["cnn_aug_gelu_bs32"],
    ]
    act_txt = ", ".join(
        f"{r['activation']} Macro F1={r['test']['f1_macro']:.3f}" for r in act_runs
    )
    hp_runs = [
        results["cnn_no_aug"],
        results["cnn_noaug_bs16"],
        results["cnn_noaug_bs64"],
        results["cnn_noaug_dropout02"],
        results["cnn_noaug_lr3e4"],
        results["cnn_noaug_adamw"],
    ]
    hp_labels = {
        "cnn_no_aug": "базовая CNN",
        "cnn_noaug_bs16": "batch size 16",
        "cnn_noaug_bs64": "batch size 64",
        "cnn_noaug_dropout02": "dropout 0.2",
        "cnn_noaug_lr3e4": "lr 3e-4",
        "cnn_noaug_adamw": "AdamW",
    }
    hp_txt = ", ".join(
        f"{hp_labels[r['name']]} — {r['test']['f1_macro']:.3f}" for r in hp_runs
    )

    q1 = (
        f"При {TRAIN_PER_CLASS} обучающих изображениях на класс лучшая собственная CNN "
        f"получила на test accuracy {cnn_best['test']['accuracy']:.3f} и Macro F1 "
        f"{cnn_best['test']['f1_macro']:.3f}. Для девяти классов этого достаточно, чтобы "
        f"уверенно отделять большую часть таксонов, но ошибки всё ещё заметны на вытянутых "
        f"диатомеях. Сеть учится с нуля, поэтому ей сложнее выделить устойчивые признаки "
        f"по небольшой выборке."
    )
    delta = best_resnet["test"]["f1_macro"] - cnn_best["test"]["f1_macro"]
    q2 = (
        f"Лучший режим ResNet18 ({best_resnet['trainable_layers']}) получил test Macro F1="
        f"{best_resnet['test']['f1_macro']:.3f}, лучшая CNN — {cnn_best['test']['f1_macro']:.3f}. "
        f"Разница составляет {delta:+.3f}. "
        + (
            "Перенос обучения здесь полезен: даже после перевода серых кадров в RGB "
            "предобученные фильтры ResNet18 дают более устойчивые признаки, чем CNN, "
            "обученная только на 80 изображениях класса."
            if delta > 0.01
            else "Заметного выигрыша от предобучения на этой выборке нет."
        )
    )
    q3 = (
        "Macro F1 по глубине fine-tuning: "
        + "; ".join(
            f"{r['trainable_layers']} = {r['test']['f1_macro']:.3f}" for r in resnets
        )
        + ". Основной прирост появился уже при разморозке layer4. "
        "Добавление layer3 почти не изменило Macro F1, а обучение всей сети "
        "дало более слабый результат, чем частичный fine-tuning."
    )
    full = results["resnet_full"]
    partial = max(
        [results["resnet_fc"], results["resnet_layer4"], results["resnet_layer3_4"]],
        key=lambda r: r["test"]["f1_macro"],
    )
    q4 = (
        f"Полный fine-tuning дал Macro F1={full['test']['f1_macro']:.3f}, "
        f"лучший частичный режим ({partial['trainable_layers']}) — {partial['test']['f1_macro']:.3f}. "
        + (
            "При 80 изображениях на класс размораживать всю сеть имеет смысл: данных достаточно, чтобы аккуратно дообучить backbone."
            if full["test"]["f1_macro"] >= partial["test"]["f1_macro"] - 0.005
            else "При таком объёме данных размораживать всю сеть не стоит: "
            "частичное дообучение сохраняет больше полезных предобученных признаков."
        )
    )
    q5 = (
        f"Сравнение активаций при одинаковых аугментациях и batch size=32: {act_txt}. "
        f"Без аугментаций Macro F1={cnn_no['test']['f1_macro']:.3f}, с аугментациями "
        f"(ReLU) Macro F1={cnn_aug['test']['f1_macro']:.3f}. "
        "На этой выборке аугментации ухудшили результат CNN: модели стало сложнее "
        "сходиться, а test Macro F1 снизился. Среди запусков с аугментациями лучше "
        "других сработала GELU, но она не обошла базовую сеть без аугментаций. "
        f"После отключения аугментаций изменение остальных параметров дало такие "
        f"значения Macro F1: {hp_txt}. Лучший вариант получился при batch size 16."
    )
    q6 = (
        "У лучшей модели ниже всего F1 у классов "
        + ", ".join(f"{name} ({score:.3f})" for name, score in worst)
        + ". Это в основном вытянутые диатомеи, которые похожи по форме и размеру кадра."
    )
    if conf:
        q7 = (
            "Чаще всего модель путает "
            + ", ".join(
                f"{a} и {b} ({n} {'ошибка' if n == 1 else 'ошибки' if n < 5 else 'ошибок'})"
                for a, b, n in conf
            )
            + ". Наиболее устойчивая путаница связана с Rhizosolenia и Pseudonitzschia: "
            "оба класса выглядят как длинные тонкие цепочки."
        )
    else:
        q7 = "На тестовой выборке устойчивых пар путаницы почти нет."
    q8 = (
        f"Для лучшей CNN ({cnn_best['name']}): {overfitting_note(cnn_best)} "
        f"Для лучшей ResNet18 ({best_resnet['name']}): {overfitting_note(best_resnet)} "
        f"Для CNN с аугментациями: {overfitting_note(cnn_aug)}"
    )
    q9 = (
        f"Лучшая конфигурация — {best_overall['name']} "
        f"({best_overall.get('trainable_layers', 'Custom CNN')}), "
        f"test accuracy={best_overall['test']['accuracy']:.3f}, "
        f"Macro F1={best_overall['test']['f1_macro']:.3f}, "
        f"лучшая эпоха {best_overall['best_epoch']}. "
        f"Она лучшая по Macro F1 на общей test-выборке. Разморозка только layer4 и fc "
        f"позволила подстроить верхние признаки ResNet18 под кадры IFCB и при этом "
        f"сохранить более общие фильтры нижних слоёв."
    )
    return [q1, q2, q3, q4, q5, q6, q7, q8, q9]


def main():
    results = load_results()
    summary = json.loads((ARTIFACTS / "summary.json").read_text())
    cnn_names = [name for name, run in results.items() if run["family"] == "cnn"]
    summary["best_cnn"] = max(
        cnn_names,
        key=lambda name: (results[name]["best_val_macro_f1"], results[name]["test"]["f1_macro"]),
    )
    stats = json.loads((ARTIFACTS / "cnn_stats.json").read_text())
    splits = json.loads((ARTIFACTS / "splits.json").read_text())

    required = [
        "cnn_no_aug",
        "cnn_aug_relu_bs32",
        "cnn_aug_leaky_bs32",
        "cnn_aug_gelu_bs32",
        "cnn_noaug_bs16",
        "cnn_noaug_bs64",
        "cnn_noaug_dropout02",
        "cnn_noaug_lr3e4",
        "cnn_noaug_adamw",
        "resnet_fc",
        "resnet_layer4",
        "resnet_layer3_4",
        "resnet_full",
    ]
    missing = [name for name in required if name not in results]
    if missing:
        raise SystemExit(f"Нет результатов: {missing}")

    out_pdf = ROOT / "report.pdf"
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
        title="Классификация планктона WHOI-Plankton",
    )
    story = []
    story.append(Paragraph("Классификация планктона WHOI-Plankton", H1))
    story.append(
        Paragraph(
            "Исследование влияния числа обучающих изображений, аугментаций, "
            "гиперпараметров собственной CNN и глубины fine-tuning ResNet18.",
            BODY,
        )
    )
    story.append(
        Paragraph(
            f"Вариант K: для обучения доступно 51–100 изображений на класс. "
            f"В экспериментах использовано <b>{TRAIN_PER_CLASS}</b> изображений на класс."
            + (f" Исходный код: {GITHUB_URL}." if GITHUB_URL else ""),
            BODY,
        )
    )

    story.append(Paragraph("1. Цель и постановка", H2))
    story.append(
        Paragraph(
            "Цель работы — оценить, насколько хорошо классифицируется планктон при ограниченном "
            "числе обучающих кадров, сравнить обучение CNN с нуля и несколько стратегий "
            "переноса обучения ResNet18. Основная метрика сравнения — Macro F1-score.",
            BODY,
        )
    )

    story.append(Paragraph("2. Данные и разбиение", H2))
    story.append(
        Paragraph(
            "В работе использован фрагмент WHOI-Plankton за 2014 год: это серые ROI, "
            "полученные прибором IFCB. Для классификации выбраны 9 классов с различимой "
            "формой клеток и достаточным числом изображений. Смешанные и служебные "
            "категории вроде mix и detritus в эксперимент не включались.",
            BODY,
        )
    )
    story.append(Paragraph("Классы: " + ", ".join(CLASSES) + ".", BODY))
    story.append(
        Paragraph(
            f"Стратифицированное разбиение с seed={SEED}: train {TRAIN_PER_CLASS}, "
            f"val {VAL_PER_CLASS}, test {TEST_PER_CLASS} изображений на класс. "
            f"Итого train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}. "
            "Все модели обучались и оценивались на одних и тех же файлах.",
            BODY,
        )
    )
    counts_table = [["Класс", "Доступно", "Train", "Val", "Test"]]
    for name, c in splits["counts"].items():
        counts_table.append([name, c["available"], c["train"], c["val"], c["test"]])
    story.append(table(counts_table, [5.2 * cm, 2.4 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm]))
    story.append(Spacer(1, 8))
    add_image(
        story,
        FIGURES_DIR / "class_examples.png",
        width=15.5 * cm,
        caption="Рисунок 1. Примеры выбранных классов после приведения к 224×224.",
    )

    story.append(Paragraph("3. Предобработка и аугментация", H2))
    story.append(Paragraph("Предобработка", H3))
    story.append(
        Paragraph(
            "Исходные кадры IFCB имеют разный размер и часто сильно вытянуты. "
            "Прямое растяжение до квадрата исказило бы пропорции клетки — один из главных "
            "морфологических признаков. Поэтому использован letterbox:",
            BODY,
        )
    )
    story.append(
        Paragraph(
            "1) изображение читается и переводится в RGB копированием grayscale-канала, "
            "потому что и собственная CNN, и ResNet18 ожидают 3 канала;<br/>"
            "2) кадр дополняется до квадрата фоном, равным медиане краевых пикселей, "
            "чтобы не искажать пропорции вытянутых клеток;<br/>"
            f"3) квадрат масштабируется до {IMAGE_SIZE}×{IMAGE_SIZE};<br/>"
            "4) значения переводятся в тензор [0, 1] и нормализуются.",
            BODY,
        )
    )
    story.append(
        Paragraph(
            f"Для собственной CNN нормализация считается по train после letterbox: "
            f"mean={[round(x, 4) for x in stats['mean']]}, "
            f"std={[round(x, 4) for x in stats['std']]}. "
            "Для ResNet18 с весами ImageNet используется стандартная нормализация "
            "pretrained-модели: mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225).",
            BODY,
        )
    )
    add_image(
        story,
        FIGURES_DIR / "preprocess_demo.png",
        width=15 * cm,
        caption="Рисунок 2. Пример letterbox для вытянутого кадра Rhizosolenia.",
    )

    story.append(Paragraph("Аугментации обучающей выборки", H3))
    story.append(
        Paragraph(
            "К train применялись случайный поворот на угол из [-180°, 180°], горизонтальное "
            "и вертикальное отражение с вероятностью 0.5, масштабирование в диапазоне 0.95–1.05, "
            "изменение яркости 0.92–1.08 и контраста 0.92–1.08. Поворот и отражения выполняются "
            "на квадратном кадре до финального resize, поэтому концы цепочек не срезаются. "
            "Validation и test проходят только детерминированную предобработку.",
            BODY,
        )
    )
    story.append(
        Paragraph(
            "Эти преобразования допустимы, потому что ориентация частицы в проточной камере IFCB "
            "произвольна, отражение не меняет таксон, а яркость/контраст имитируют небольшие "
            "колебания освещения. Полный поворот полезнее фиксированных 90°, так как клетки "
            "часто лежат под произвольным углом.",
            BODY,
        )
    )
    story.append(
        Paragraph(
            "Не использовались: сильный RandomResizedCrop и агрессивный crop — они срезают "
            "концы цепочек Rhizosolenia/Pseudonitzschia и щетинки Chaetoceros; сильный color jitter "
            "и сдвиг hue — кадры почти бесцветные, цвет не является биологическим признаком; "
            "перспективные искажения и elastic transform — они меняют форму клетки; Cutout/"
            "RandomErasing — могут удалить диагностический фрагмент при малом размере объекта.",
            BODY,
        )
    )
    add_image(
        story,
        FIGURES_DIR / "aug_demo.png",
        width=15.5 * cm,
        caption="Рисунок 3. Примеры аугментаций на кадре Chaetoceros.",
    )

    story.append(Paragraph("4. Эксперимент с аугментациями", H2))
    no_aug = results["cnn_no_aug"]
    with_aug = results["cnn_aug_relu_bs32"]
    story.append(
        Paragraph(
            "Собственная CNN обучалась дважды с одинаковыми гиперпараметрами "
            f"(ReLU, batch size={CNN_BASE['batch_size']}, Adam, lr={CNN_BASE['lr']}, "
            f"dropout={CNN_BASE['dropout']}): без аугментаций и с выбранной схемой.",
            BODY,
        )
    )
    aug_table = [
        ["Режим", "Best epoch", "Val Macro F1", "Test Acc", "Test Macro F1", "Train acc", "Val acc"],
        [
            "Без аугментаций",
            no_aug["best_epoch"],
            fmt(no_aug["best_val_macro_f1"]),
            fmt(no_aug["test"]["accuracy"]),
            fmt(no_aug["test"]["f1_macro"]),
            fmt(no_aug["history"]["train_acc"][no_aug["best_epoch"] - 1]),
            fmt(no_aug["history"]["val_acc"][no_aug["best_epoch"] - 1]),
        ],
        [
            "С аугментациями",
            with_aug["best_epoch"],
            fmt(with_aug["best_val_macro_f1"]),
            fmt(with_aug["test"]["accuracy"]),
            fmt(with_aug["test"]["f1_macro"]),
            fmt(with_aug["history"]["train_acc"][with_aug["best_epoch"] - 1]),
            fmt(with_aug["history"]["val_acc"][with_aug["best_epoch"] - 1]),
        ],
    ]
    story.append(table(aug_table))
    story.append(Spacer(1, 6))
    delta_f1 = with_aug["test"]["f1_macro"] - no_aug["test"]["f1_macro"]
    story.append(
        Paragraph(
            f"Разница test Macro F1 (с аугментациями минус без них) равна {delta_f1:+.3f}. "
            "Без аугментаций качество выше, поэтому для ResNet18 использовалась схема без "
            "случайных аугментаций. "
            + overfitting_note(no_aug)
            + " Для CNN с аугментациями: "
            + overfitting_note(with_aug),
            BODY,
        )
    )
    add_image(
        story,
        Path(no_aug["history_plot"]),
        width=15.5 * cm,
        caption="Рисунок 4. Кривые обучения CNN без аугментаций.",
    )
    add_image(
        story,
        Path(with_aug["history_plot"]),
        width=15.5 * cm,
        caption="Рисунок 5. Кривые обучения CNN с аугментациями.",
    )

    story.append(Paragraph("5. Собственная CNN", H2))
    story.append(
        Paragraph(
            "Собственная сеть принимает вход 3×224×224 и состоит из четырёх блоков "
            "Conv2D(3×3, padding=1) → BatchNorm → Activation → MaxPool 2×2 с каналами "
            "32, 64, 128, 256; AdaptiveAvgPool; Linear(256→128) → Activation → Dropout → "
            f"Linear(128→{len(CLASSES)}). Максимум {MAX_EPOCHS} эпох, early stopping по "
            "val Macro F1 с patience=8, на test оценивается checkpoint с лучшим val Macro F1.",
            BODY,
        )
    )
    story.append(
        Paragraph(
            "Сначала сравнены CNN без аугментаций и с аугментациями, затем активации "
            "ReLU / LeakyReLU / GELU. После выбора лучшей схемы без аугментаций дополнительно "
            "исследованы batch size 16/32/64, dropout 0.2/0.4, learning rate 1e-3/3e-4 и "
            "оптимизаторы Adam/AdamW. В каждом дополнительном запуске менялся один параметр.",
            BODY,
        )
    )
    cnn_table = [[
        "Запуск", "Aug", "Act", "Batch", "Drop", "Opt", "LR", "Best ep", "Val F1", "Test F1"
    ]]
    for name in required:
        if not name.startswith("cnn_"):
            continue
        r = results[name]
        cnn_table.append([
            name,
            "да" if r["augment"] else "нет",
            r["activation"],
            r["batch_size"],
            r["dropout"],
            r["optimizer"],
            r["lr"],
            r["best_epoch"],
            fmt(r["best_val_macro_f1"]),
            fmt(r["test"]["f1_macro"]),
        ])
    story.append(table(cnn_table))
    story.append(Spacer(1, 6))
    best_cnn = results[summary["best_cnn"]]
    story.append(
        Paragraph(
            f"По val Macro F1 среди всех запусков CNN выбрана конфигурация "
            f"<b>{best_cnn['name']}</b> (activation={best_cnn['activation']}, "
            f"аугментации={'да' if best_cnn['augment'] else 'нет'}).",
            BODY,
        )
    )
    for name in ["cnn_aug_leaky_bs32", "cnn_aug_gelu_bs32"]:
        add_image(
            story,
            Path(results[name]["history_plot"]),
            width=15.5 * cm,
            caption=f"Кривые обучения {name}.",
        )

    story.append(Paragraph("6. ResNet18 и transfer learning", H2))
    story.append(
        Paragraph(
            "Использована ResNet18 с весами ImageNet1K_V1. Слой fc заменён на линейный слой "
            f"с {len(CLASSES)} выходами. Проверены четыре режима: только fc; layer4+fc; "
            "layer3+layer4+fc; полный fine-tuning. Замороженные BatchNorm оставались в eval. "
            f"Для ResNet использовалась схема аугментации, выбранная по CNN: "
            f"{'с аугментациями' if summary['resnet_augment'] else 'без аугментаций'}. "
            "Оптимизатор AdamW, batch size=32, weight decay=1e-4. Learning rate: "
            "1e-3 для fc, 1e-4 для частичной разморозки, 5e-5 для полного fine-tuning.",
            BODY,
        )
    )
    res_table = [[
        "Режим", "Trainable layers", "LR", "Best epoch", "Val F1", "Test Acc", "Test Macro F1", "Params"
    ]]
    for name in ["resnet_fc", "resnet_layer4", "resnet_layer3_4", "resnet_full"]:
        r = results[name]
        res_table.append([
            name,
            r["trainable_layers"],
            r["lr"],
            r["best_epoch"],
            fmt(r["best_val_macro_f1"]),
            fmt(r["test"]["accuracy"]),
            fmt(r["test"]["f1_macro"]),
            r["trainable_params"],
        ])
    story.append(table(res_table))
    story.append(Spacer(1, 6))
    for name in ["resnet_fc", "resnet_layer4", "resnet_layer3_4", "resnet_full"]:
        add_image(
            story,
            Path(results[name]["history_plot"]),
            width=15.5 * cm,
            caption=f"Кривые обучения {name}.",
        )

    story.append(PageBreak())
    story.append(Paragraph("7. Метрики на test и confusion matrix", H2))
    story.append(
        Paragraph(
            "Ниже приведены Accuracy, Balanced Accuracy, macro Precision/Recall/F1 и F1 по классам. "
            "Для каждой модели сохранена модель с лучшим val Macro F1. "
            "Так как в test одинаковое число изображений каждого класса, "
            "Balanced Accuracy совпадает с обычной accuracy и с macro Recall.",
            BODY,
        )
    )

    metric_header = ["Модель", "Acc", "Bal. Acc", "Precision", "Recall", "Macro F1"]
    metric_rows = [metric_header]
    for name in required:
        t = results[name]["test"]
        metric_rows.append([
            name,
            fmt(t["accuracy"]),
            fmt(t["balanced_accuracy"]),
            fmt(t["precision_macro"]),
            fmt(t["recall_macro"]),
            fmt(t["f1_macro"]),
        ])
    story.append(table(metric_rows, [4.6 * cm, 2.1 * cm, 2.2 * cm, 2.3 * cm, 2.2 * cm, 2.3 * cm]))
    story.append(Spacer(1, 8))

    for name in required:
        r = results[name]
        story.append(Paragraph(f"Модель {name}", H3))
        story.append(Paragraph(overfitting_note(r), BODY))
        f1_table = [["Класс", "Precision", "Recall", "F1", "Support"]]
        for cls, vals in r["test"]["per_class"].items():
            f1_table.append([
                cls,
                fmt(vals["precision"]),
                fmt(vals["recall"]),
                fmt(vals["f1"]),
                vals["support"],
            ])
        story.append(table(f1_table, [5.2 * cm, 2.6 * cm, 2.6 * cm, 2.4 * cm, 2.4 * cm]))
        story.append(Spacer(1, 6))
        add_image(
            story,
            Path(r["cm_plot"]),
            width=14.5 * cm,
            caption=f"Confusion matrix модели {name} на test.",
        )

    story.append(Paragraph("8. Сравнение моделей", H2))
    cmp_header = [
        "Model", "Trainable layers", "Batch size", "Activation",
        "Optimizer", "LR", "Best epoch", "Accuracy", "Macro F1",
    ]
    cmp_rows = [cmp_header]
    cmp_rows.append([
        "Custom CNN",
        "all",
        best_cnn["batch_size"],
        best_cnn["activation"],
        best_cnn["optimizer"],
        best_cnn["lr"],
        best_cnn["best_epoch"],
        fmt(best_cnn["test"]["accuracy"]),
        fmt(best_cnn["test"]["f1_macro"]),
    ])
    for name in ["resnet_fc", "resnet_layer4", "resnet_layer3_4", "resnet_full"]:
        r = results[name]
        cmp_rows.append([
            "ResNet18",
            r["trainable_layers"],
            r["batch_size"],
            "ReLU (ResNet)",
            r["optimizer"],
            r["lr"],
            r["best_epoch"],
            fmt(r["test"]["accuracy"]),
            fmt(r["test"]["f1_macro"]),
        ])
    story.append(table(cmp_rows))
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "Общие условия: одинаковые train/val/test, вход 224×224, максимум 50 эпох, "
            "early stopping, выбор checkpoint по val Macro F1. CNN нормализована статистиками "
            "train, ResNet18 — статистиками ImageNet. Итоговая CNN обучалась без аугментаций; "
            "у ResNet дополнительный dropout не добавлялся.",
            BODY,
        )
    )

    story.append(Paragraph("9. Исследовательские выводы", H2))
    questions = [
        "Насколько хорошо собственная CNN работает при заданном количестве изображений?",
        "Даёт ли transfer learning преимущество перед обучением CNN с нуля?",
        "Как глубина fine-tuning влияет на качество ResNet18?",
        "Есть ли смысл размораживать всю сеть при данном количестве данных?",
        "Как изменение параметров собственной CNN влияет на результат?",
        "Какие классы классифицируются хуже всего?",
        "Какие классы чаще всего путаются между собой?",
        "Наблюдаются ли признаки переобучения?",
        "Какая конфигурация показала лучший результат и почему?",
    ]
    answers = build_conclusions(results, summary)
    for i, (q, a) in enumerate(zip(questions, answers), start=1):
        story.append(Paragraph(f"{i}. {q}", H3))
        story.append(Paragraph(a, BODY))

    story.append(Paragraph("10. Воспроизводимость", H2))
    story.append(
        Paragraph(
            "Все эксперименты запускаются из папки plankton_classification. "
            "Разбиение данных сохраняется в artifacts/splits.json, поэтому повторный "
            "запуск использует те же train, validation и test. Для обучения достаточно "
            "выполнить python run_experiments.py, для сборки отчёта — python make_report.py."
            + (f" Исходный код: {GITHUB_URL}." if GITHUB_URL else ""),
            BODY,
        )
    )

    doc.build(story)
    print(f"saved {out_pdf}")


if __name__ == "__main__":
    main()
