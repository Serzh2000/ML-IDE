"""A short guide from the desired model output to training and evaluation."""
from __future__ import annotations

from html import escape

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QDialog, QHBoxLayout, QLabel, QPushButton

from ..i18n import lang
from . import winflags


_TASKS = (
    ("classify", "Один класс для всего изображения", "One class for the whole image"),
    ("detect", "Прямоугольные рамки объектов", "Axis-aligned object boxes"),
    ("segment", "Отдельный контур каждого объекта", "A separate mask for each object"),
    ("semantic", "Класс каждого пикселя", "A class for every pixel"),
    ("obb", "Рамки под углом", "Rotated object boxes"),
    ("pose", "Ключевые точки объектов", "Object keypoints"),
    ("track", "Постоянные ID объектов на видео", "Persistent object IDs across video frames"),
)

_GUIDES = {
    "ru": {
        "classify": (
            "Классификация присваивает изображению одну метку. Например, «годен» или «брак».",
            "Импортируйте фотографии, создайте классы и назначьте каждому кадру один класс инструментом «Класс кадра» (T).",
            "В экспорте выберите «YOLO Классификация изображений» и семейство YOLO26, YOLO11 или YOLOv8 для весов -cls.",
            "В «Результатах обучения» посмотрите точность top-1 и проверьте класс на новом фото. На размеченном проекте выберите «Классификация» для оценки top-1.",
        ),
        "detect": (
            "Детектор находит объекты и выдаёт рамку, класс и уверенность для каждого кадра. Трекер связывает эти рамки между кадрами и сохраняет ID объекта.",
            "Импортируйте фотографии и обведите каждый объект инструментом «Рамка» (W). Назначьте рамке класс.",
            "В экспорте выберите «Детекция - Ultralytics (YOLO / RT-DETR)». Для быстрой пробы подойдёт YOLO размера n. У RT-DETR есть размеры l и x.",
            "В «Результатах обучения» посмотрите mAP и проверьте рамки на новом фото. В оценке размеченного проекта выберите «Детекция» для precision, recall и IoU.",
        ),
        "segment": (
            "Сегментация экземпляров выдаёт отдельную маску каждого объекта, даже если на фото несколько объектов одного класса.",
            "Обведите каждый объект инструментом «Полигон» (P) и назначьте класс. Инструмент «Клик (SAM)» (G) помогает набросать контур для последующей правки.",
            "В экспорте выберите «YOLO Сегментация» и семейство YOLO26, YOLO11 или YOLOv8 для весов -seg.",
            "В «Результатах обучения» посмотрите mAP масок и проверьте контуры на новом фото. В оценке проекта выберите «Сегментация» для метрик по маскам объектов.",
        ),
        "semantic": (
            "Семантическая сегментация строит карту классов для всей картинки. Например, каждый пиксель получает класс «дорога», «тротуар» или «небо».",
            "Разметьте области инструментом «Полигон» (P). Пиксели вне полигонов получают класс фона, а в зоне перекрытия побеждает последний полигон.",
            "В экспорте выберите «Семантическая сегментация» и YOLO26. Формат YOLO26-sem сохраняет PNG-маски с ID классов в masks/.",
            "В «Результатах обучения» посмотрите цветную маску на фото. В оценке проекта выберите «Семантическая сегментация» для точности по пикселям, mIoU и IoU отдельных классов.",
        ),
        "obb": (
            "OBB выдаёт повёрнутую рамку вдоль объекта. Это удобно для кораблей, машин и зданий на аэроснимках.",
            "Выберите «Повёрнутая рамка» (O). Протяните линию вдоль объекта и щёлкните, чтобы задать ширину. Для поворота используйте [ и ].",
            "В экспорте выберите «YOLO Повёрнутые рамки» и семейство YOLO26, YOLO11 или YOLOv8 для весов -obb.",
            "На новом фото в «Результатах обучения» проверьте углы рамок. В оценке проекта выберите «Повёрнутые рамки» для IoU с учётом поворота.",
        ),
        "pose": (
            "Модель позы выдаёт рамку и координаты заданных точек. Например, плечи, локти и запястья человека.",
            "Откройте «Правка → Настроить ключевые точки» и задайте их порядок. Инструментом «Ключевые точки» (K) нарисуйте рамку и расставьте точки по порядку.",
            "В экспорте выберите «YOLO Ключевые точки (Pose)» и семейство YOLO26, YOLO11 или YOLOv8 для весов -pose.",
            "Проверьте точки на новом фото. В оценке проекта выберите «Ключевые точки» и смотрите PCK@0.2 — долю точек, попавших в допустимое расстояние, равное 20% длинной стороны рамки.",
        ),
        "track": (
            "Трекер связывает рамки одного объекта между кадрами и присваивает ему постоянный ID. Для запуска на видео рамки даёт отдельный детектор.",
            "Подготовьте не менее двух размеченных видеопоследовательностей. Используйте MOTChallenge (img1/ и gt/gt.txt) или CVAT Video (annotations.xml и изображения кадров). Сохраняйте ID объекта между кадрами и добавьте разные объекты одного класса в близких кадрах.",
            "Для ML IDE откройте «Инструменты → Обучение и проверка трекера», укажите папку и выходной .json. Программа разделит данные по целым видео и обучит трекер на CPU. Встроенный ByteTrack можно запустить сразу с готовым детектором.",
            "Смотрите IDF1, MOTA и смены ID. Для проверки всей связки укажите детектор .pt или .onnx. Кнопка «Открыть видеотест» покажет ID и траектории на видео или камере.",
        ),
    },
    "en": {
        "classify": (
            "Image classification assigns one label to the whole image. For example, pass or reject.",
            "Import photos, create classes and assign one class per image with the Image class tool (T).",
            "In dataset export, choose YOLO Image classification and select YOLO26, YOLO11 or YOLOv8 for -cls weights.",
            "Check top-1 accuracy in Training results and try a new photo. Choose Classification in project evaluation to measure top-1 on annotated images.",
        ),
        "detect": (
            "A detector returns a box, class and confidence for each object in a frame. A tracker links boxes across frames to preserve an object's ID.",
            "Import photos, draw around every object with the Box tool (W), and assign each box a class.",
            "In dataset export, choose Detection - Ultralytics (YOLO / RT-DETR). Use YOLO size n for a quick trial. RT-DETR offers sizes l and x.",
            "Check mAP in Training results and try the boxes on a new photo. Choose Detection in project evaluation for precision, recall and IoU.",
        ),
        "segment": (
            "Instance segmentation gives every object its own mask, including objects of the same class in one image.",
            "Outline each object with the Polygon tool (P) and assign a class. Click (SAM) (G) can draft a contour for you to refine.",
            "In dataset export, choose YOLO Segmentation and select YOLO26, YOLO11 or YOLOv8 for -seg weights.",
            "Check mask mAP in Training results and inspect contours on a new photo. Choose Segmentation in project evaluation for object-mask metrics.",
        ),
        "semantic": (
            "Semantic segmentation builds a class map of the whole image. For example, every pixel can be labeled road, sidewalk or sky.",
            "Label areas with the Polygon tool (P). Uncovered pixels become background, and the last polygon takes precedence wherever two regions overlap.",
            "In dataset export, choose Semantic segmentation and YOLO26. The YOLO26-sem format writes class-index PNG masks to masks/.",
            "Inspect the colored mask on a photo in Training results. Choose Semantic segmentation in project evaluation for pixel accuracy, mIoU and per-class IoU.",
        ),
        "obb": (
            "An oriented bounding box (OBB) follows the angle of the object. This works well for ships, vehicles and buildings in aerial images.",
            "Select Rotated box (O). Drag along the object and click to set its width. Use [ and ] to rotate the box.",
            "In dataset export, choose YOLO Rotated Boxes and select YOLO26, YOLO11 or YOLOv8 for -obb weights.",
            "Inspect box angles on a new photo in Training results. Choose Rotated boxes in project evaluation to measure IoU using their rotated geometry.",
        ),
        "pose": (
            "A pose model returns a box and coordinates for predefined points, such as a person's shoulders, elbows and wrists.",
            "Open Edit → Configure keypoints and set their order. With the Keypoints tool (K), draw a box and place the points in order.",
            "In dataset export, choose YOLO Keypoints (Pose) and select YOLO26, YOLO11 or YOLOv8 for -pose weights.",
            "Inspect keypoints on a new photo. Choose Keypoints in project evaluation and check PCK@0.2, the share of keypoints within 20% of the longer box side.",
        ),
        "track": (
            "A tracker links an object's boxes across video frames and gives it a persistent ID. When testing on video, a separate detector provides the boxes.",
            "Prepare at least two annotated video sequences in MOTChallenge (img1/ and gt/gt.txt) or CVAT Video (annotations.xml and frame images). Keep object IDs consistent across frames and include distinct objects of the same class.",
            "For ML IDE, open Tools → Train and evaluate a tracker, select a dataset folder and an output .json. The app splits complete videos and trains the tracker on the CPU. You can run the built-in ByteTrack right away with an existing detector.",
            "Check IDF1, MOTA and ID switches. Add a .pt or .onnx detector to evaluate the full pipeline. Open the live test to see IDs and trajectories on video or a camera feed.",
        ),
    },
}

_WEIGHTS = {
    "ru": (
        "В экспорте оставьте «Создать train.py». Откройте «Обучение» (Ctrl+Shift+T), при необходимости установите Ultralytics и запустите обучение.",
        "Начальные веса",
        "Для первого запуска выберите стандартные предобученные веса. «Дообучить свои веса .pt» создаёт новый запуск на вашем датасете. «Обучить с нуля» берёт стандартную архитектуру или ваш .yaml и инициализирует веса. Для прерванного запуска используйте «Продолжить из чекпоинта» и last.pt.",
        "Для проверки готового .pt или .onnx откройте отдельный размеченный проект, затем «Инструменты → Проверка разметки моделью → Оценить модель на размеченных изображениях проекта».",
    ),
    "en": (
        "Keep Create train.py checked when exporting. Open Training (Ctrl+Shift+T), install Ultralytics if needed, and start training.",
        "Initial weights",
        "Start with standard pretrained weights for a first run. Fine-tune your own .pt starts a new run on your exported dataset. Train from scratch initializes weights for the selected architecture or your own .yaml. To continue an interrupted run, choose Resume from checkpoint and open last.pt.",
        "To test a finished .pt or .onnx, open a separate annotated project, then Tools → Check annotations with a model → Evaluate model on annotated project images.",
    ),
}


class TaskGuideDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._language = "en" if lang() == "en" else "ru"
        english = self._language == "en"
        self.setWindowTitle("ML task guide" if english else "Путеводитель по задачам ML")
        self.resize(720, 560)
        layout = winflags.scroll_layout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(12)

        label = QLabel("What should the model return?" if english else "Что должна выдавать модель?")
        self.task = QComboBox()
        self.task.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.task.setMinimumContentsLength(12)
        for task_id, ru, en in _TASKS:
            self.task.addItem(en if english else ru, task_id)
        label.setBuddy(self.task)
        layout.addWidget(label)
        layout.addWidget(self.task)

        self.body = QLabel()
        self.body.setWordWrap(True)
        self.body.setTextFormat(Qt.RichText)
        self.body.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.body)
        layout.addStretch()

        buttons = QHBoxLayout()
        buttons.addStretch()
        close = QPushButton("Close" if english else "Закрыть")
        close.clicked.connect(self.accept)
        buttons.addWidget(close)
        layout.addLayout(buttons)

        self.task.setCurrentIndex(self.task.findData("detect"))
        self.task.currentIndexChanged.connect(self._show_task)
        self._show_task()

    def _show_task(self):
        task = self.task.currentData()
        overview, labels, training, review = _GUIDES[self._language][task]
        headings = ("Data and labels", "Training", "Evaluation") if self._language == "en" else (
            "Данные и разметка", "Обучение", "Проверка")
        sections = list(zip(headings, (labels, training, review)))
        if task != "track":
            launch, weights_title, weights, evaluation = _WEIGHTS[self._language]
            sections[1] = (headings[1], f"{training} {launch}")
            sections[2] = (headings[2], f"{review} {evaluation}")
            sections.insert(2, (weights_title, weights))
        content = "".join(f"<p><b>{escape(title)}</b><br>{escape(description)}</p>" for title, description in sections)
        self.body.setText(f"<p>{escape(overview)}</p>{content}")
