import json
# Caminho do arquivo para salvar as regiões
REGION_SAVE_PATH = "regions.json"

# Função para salvar as regiões em um arquivo JSON
def save_regions():
    data = []
    for region in counting_regions:
        # Sempre pega as coordenadas atuais do polígono e a contagem
        coords = list(region["polygon"].exterior.coords)
        data.append({
            "name": region.get("name", "Region"),
            "polygon": coords,
            "region_color": region["region_color"],
            "text_color": region["text_color"],
            "counts": region.get("counts", 0)
        })
    with open(REGION_SAVE_PATH, "w") as f:
        json.dump(data, f)

# Função para carregar as regiões do arquivo JSON
def load_regions():
    import os
    if not os.path.exists(REGION_SAVE_PATH):
        return
    with open(REGION_SAVE_PATH, "r") as f:
        data = json.load(f)
    counting_regions.clear()
    for region in data:
        counting_regions.append({
            "name": region.get("name", "Region"),
            "polygon": Polygon(region["polygon"]),
            "counts": region.get("counts", 0),
            "dragging": False,
            "region_color": tuple(region["region_color"]),
            "text_color": tuple(region["text_color"])
        })
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
# =============================
# MODIFICAÇÃO: Removida a exibição visual da auto detecção de objetos/pessoas e tracking
# As seguintes linhas foram comentadas para não mostrar as caixas, labels e linhas de tracking das detecções:
# - annotator.box_label(box, str(names[cls]), color=colors(cls, True)) (linha ~120)
# - track.append((float(bbox_center[0]), float(bbox_center[1]))) (linha ~123)
# - cv2.polylines(frame, [points], isClosed=False, color=colors(cls, True), thickness=track_thickness) (linha ~126)
# =============================

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any, List

import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.point import Point

from ultralytics import YOLO
from ultralytics.utils.files import increment_path
from ultralytics.utils.plotting import Annotator, colors

track_history = defaultdict(list)
# Dicionário para rastrear quais objetos já foram contados em cada região
tracked_objects = defaultdict(set)  # {region_index: {track_id1, track_id2, ...}}

current_region = None
current_vertex = None  # (region, vertex_idx)
#poligonos de contagem
counting_regions = [
    {
        "name": "Ultralytics YOLO Rectangle Region",
        # Polígono retangular com pontos distintos
        "polygon": Polygon([(210, 320), (220, 320), (220, 360), (210, 360)]),  # Polygon points
        "counts": 0,
        "dragging": True,
        "region_color": (37, 255, 225),  # BGR Value
        "text_color": (0, 0, 0),  # Region Text Color
    },
    # ...
]


def mouse_callback(event: int, x: int, y: int, flags: int, param: Any) -> None:
    """
    Handle mouse events for region manipulation in the video frame.

    This function enables interactive region selection and dragging functionality for counting regions. It responds to
    mouse button down, move, and up events to allow users to select and reposition counting regions in real-time.

    Args:
        event (int): The mouse event type (e.g., cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEMOVE).
        x (int): The x-coordinate of the mouse pointer.
        y (int): The y-coordinate of the mouse pointer.
        flags (int): Additional flags passed by OpenCV.
        param (Any): Additional parameters passed to the callback.

    Examples:
        Set up mouse callback for interactive region manipulation
        >>> cv2.setMouseCallback("window_name", mouse_callback)
    """

    global current_region, current_vertex
    VERTEX_RADIUS = 10  # pixels

    def point_dist(p1, p2):
        return ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2) ** 0.5

    # Mouse left button down event
    if event == cv2.EVENT_LBUTTONDOWN:
        # Primeiro, verifica se clicou próximo de algum vértice
        for region in counting_regions:
            coords = list(region["polygon"].exterior.coords)[:-1]  # Remove ponto duplicado do fechamento
            for idx, pt in enumerate(coords):
                if point_dist((x, y), pt) < VERTEX_RADIUS:
                    current_vertex = (region, idx)
                    region["dragging_vertex"] = True
                    return
        # Se não clicou em vértice, verifica se clicou dentro do polígono
        for region in counting_regions:
            if region["polygon"].contains(Point((x, y))):
                current_region = region
                current_region["dragging"] = True
                current_region["offset_x"] = x
                current_region["offset_y"] = y
                return

    # Mouse move event
    elif event == cv2.EVENT_MOUSEMOVE:
        # Arrastando vértice mantendo o centro do polígono
        if current_vertex is not None:
            region, idx = current_vertex
            coords = list(region["polygon"].exterior.coords)[:-1]
            n = len(coords)
            if n < 3:
                return
            # Calcula centro atual
            cx = sum([p[0] for p in coords]) / n
            cy = sum([p[1] for p in coords]) / n
            # Vetor do centro ao vértice original
            vx0, vy0 = coords[idx][0] - cx, coords[idx][1] - cy
            # Vetor do centro ao novo ponto
            vx1, vy1 = x - cx, y - cy
            # Fator de escala
            if vx0 == 0 and vy0 == 0:
                scale = 1.0
            else:
                norm0 = (vx0 ** 2 + vy0 ** 2) ** 0.5
                norm1 = (vx1 ** 2 + vy1 ** 2) ** 0.5
                scale = norm1 / norm0 if norm0 > 0 else 1.0
            # Ângulo de rotação
            import math
            ang0 = math.atan2(vy0, vx0)
            ang1 = math.atan2(vy1, vx1)
            dtheta = ang1 - ang0
            # Aplica transformação a todos os vértices
            new_coords = []
            for i, (px, py) in enumerate(coords):
                vx, vy = px - cx, py - cy
                r = (vx ** 2 + vy ** 2) ** 0.5 * scale
                theta = math.atan2(vy, vx) + dtheta if i == idx else math.atan2(vy, vx)
                if i == idx:
                    # Força o vértice arrastado exatamente na posição do mouse
                    new_coords.append((x, y))
                else:
                    nx = cx + r * math.cos(theta)
                    ny = cy + r * math.sin(theta)
                    new_coords.append((nx, ny))
            poly = Polygon(new_coords)
            if not poly.is_valid:
                poly = poly.buffer(0)
            region["polygon"] = poly
            return
        # Arrastando polígono inteiro
        if current_region is not None and current_region["dragging"]:
            dx = x - current_region["offset_x"]
            dy = y - current_region["offset_y"]
            new_coords = [(p[0] + dx, p[1] + dy) for p in current_region["polygon"].exterior.coords[:-1]]
            poly = Polygon(new_coords)
            if not poly.is_valid:
                poly = poly.buffer(0)
            current_region["polygon"] = poly
            current_region["offset_x"] = x
            current_region["offset_y"] = y
            return

    # Mouse left button up event
    elif event == cv2.EVENT_LBUTTONUP:
        if current_vertex is not None:
            region, idx = current_vertex
            region["dragging_vertex"] = False
            current_vertex = None
            save_regions()  # Salva ao finalizar arrasto de vértice
            return
        if current_region is not None and current_region["dragging"]:
            current_region["dragging"] = False
            current_region = None
            save_regions()  # Salva ao finalizar arrasto do polígono
            return


def run(
    weights: str = "yolov8n.pt",
    source: str = None,
    device: str = "cpu",
    view_img: bool = False,
    save_img: bool = False,
    exist_ok: bool = False,
    classes: List[int] = None,
    line_thickness: int = 2,
    track_thickness: int = 2,
    region_thickness: int = 2,
    skip_frames: int = 1,
    batch_size: int = 1,
) -> None:
    """
    Run object detection and counting within specified regions using YOLO and ByteTrack.

    This function performs real-time object detection, tracking, and counting within user-defined polygonal or
    rectangular regions. It supports interactive region manipulation, multiple counting areas, and both live viewing
    and video saving capabilities.

    Args:
        weights (str): Path to the YOLO model weights file.
        source (str): Path to the input video file.
        device (str): Processing device specification ('cpu', '0', '1', etc.).
        view_img (bool): Display results in a live window.
        save_img (bool): Save processed video to file.
        exist_ok (bool): Overwrite existing output files without incrementing.
        classes (List[int], optional): Specific class IDs to detect and track.
        line_thickness (int): Thickness of bounding box lines.
        track_thickness (int): Thickness of object tracking lines.
        region_thickness (int): Thickness of counting region boundaries.

    Examples:
        Run region counting with default settings
        >>> run(source="video.mp4", view_img=True)

        Run with custom model and specific classes
        >>> run(weights="yolo11s.pt", source="traffic.mp4", classes=[0, 2, 3], device="0")
    """


    # Carregar regiões salvas, se existirem
    load_regions()
    # Zerar a contagem de cada região no início da execução
    for region in counting_regions:
        region["counts"] = 0
    
    # Debug: Mostrar informações das regiões carregadas
    print("=== REGIÕES CARREGADAS ===")
    for i, region in enumerate(counting_regions):
        coords = list(region["polygon"].exterior.coords)
        print(f"Região {i}: {region.get('name', 'Region')}")
        print(f"  Coordenadas: {coords}")
        print(f"  Área: {region['polygon'].area:.2f}")
        print(f"  Centro: ({region['polygon'].centroid.x:.1f}, {region['polygon'].centroid.y:.1f})")
    print("========================")
    
    # Informações sobre otimização
    if skip_frames > 1:
        print(f"🚀 OTIMIZAÇÃO ATIVADA: Processando 1 a cada {skip_frames} frames")
        print(f"   Redução de processamento: {((skip_frames-1)/skip_frames)*100:.1f}%")
    else:
        print("📊 Processando todos os frames (sem otimização)")
    print("========================")
    
    # Limpar o tracking de objetos
    tracked_objects.clear()
    
    # Variáveis para tracking de estatísticas
    all_detected_persons = set()  # Todas as pessoas únicas detectadas
    
    vid_frame_count = 0

    # Check source path
    if not Path(source).exists():
        raise FileNotFoundError(f"Source path '{source}' does not exist.")

    # Setup Model
    model = YOLO(f"{weights}")
    model.to("cuda") if device == "0" else model.to("cpu")

    # Extract classes names
    names = model.names

    # Video setup
    videocapture = cv2.VideoCapture(source)
    frame_width = int(videocapture.get(3))
    frame_height = int(videocapture.get(4))
    fps = int(videocapture.get(5))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    # Output setup
    save_dir = increment_path(Path("ultralytics_rc_output") / "exp", exist_ok)
    save_dir.mkdir(parents=True, exist_ok=True)
    video_writer = cv2.VideoWriter(str(save_dir / f"{Path(source).stem}.avi"), fourcc, fps, (frame_width, frame_height))

    # Iterate over video frames
    while videocapture.isOpened():
        success, frame = videocapture.read()
        if not success:
            break
        vid_frame_count += 1

        # Skip frames if skip_frames > 1
        if skip_frames > 1 and (vid_frame_count - 1) % skip_frames != 0:
            # Still write the frame to output if save_img is enabled
            if save_img:
                video_writer.write(frame)
            continue

        # Extract the results
        results = model.track(frame, persist=True, classes=classes, conf=0.1)

        if results[0].boxes is not None and len(results[0].boxes) > 0:
            if results[0].boxes.is_track:
                boxes = results[0].boxes.xyxy.cpu()
                track_ids = results[0].boxes.id.int().cpu().tolist()
                clss = results[0].boxes.cls.cpu().tolist()
                confidences = results[0].boxes.conf.cpu().tolist()

                annotator = Annotator(frame, line_width=line_thickness, example=str(names))
                
                # Debug: Mostrar quantas detecções existem
                if vid_frame_count % 30 == 0:  # Print a cada 30 frames
                    print(f"Frame {vid_frame_count}: {len(track_ids)} objetos detectados - Classes: {clss}")

                for box, track_id, cls, conf in zip(boxes, track_ids, clss, confidences):
                    bbox_center = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2  # Bbox center
                    
                    # Debug: Mostrar todas as detecções e suas posições
                    if vid_frame_count % 30 == 0:
                        print(f"  Objeto {track_id} - Classe: {cls} ({names.get(int(cls), 'unknown')}) - Centro: ({bbox_center[0]:.1f}, {bbox_center[1]:.1f}) - Conf: {conf:.2f}")
                    
                    # Processar apenas pessoas (classe 0 no COCO dataset)
                    if cls != 0:  # 0 = person
                        continue
                    
                    # Registrar todas as pessoas detectadas
                    all_detected_persons.add(track_id)
                    
                    # Verificar se a pessoa está dentro de alguma região
                    inside_region = False
                    for region_idx, region in enumerate(counting_regions):
                        point_in_region = region["polygon"].contains(Point((bbox_center[0], bbox_center[1])))
                        if point_in_region:
                            inside_region = True
                            if vid_frame_count % 30 == 0:
                                print(f"    Pessoa {track_id} está DENTRO da região {region_idx}")
                            break
                    
                    # SEMPRE exibir todas as pessoas detectadas com quadrado vermelho
                    # Verde apenas para pessoas dentro da região
                    if inside_region:
                        annotator.box_label(box, f"Person #{track_id} (DENTRO) {conf:.2f}", color=(0, 255, 0))
                    else:
                        annotator.box_label(box, f"Person #{track_id} {conf:.2f}", color=(0, 0, 255))

                    track = track_history[track_id]  # Tracking Lines plot
                    # track.append((float(bbox_center[0]), float(bbox_center[1])))  # Linha comentada para não exibir tracking
                    # if len(track) > 30:
                    #     track.pop(0)
                    # points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
                    # cv2.polylines(frame, [points], isClosed=False, color=colors(cls, True), thickness=track_thickness)  # Linha comentada para não exibir tracking

                    # Check if detection inside region (contagem apenas dentro da região real)
                    for region_idx, region in enumerate(counting_regions):
                        if region["polygon"].contains(Point((bbox_center[0], bbox_center[1]))):
                            # Só conta se o objeto ainda não foi contado nesta região
                            if track_id not in tracked_objects[region_idx]:
                                region["counts"] += 1
                                tracked_objects[region_idx].add(track_id)
                                print(f"*** NOVA PESSOA DETECTADA na região '{region.get('name', 'Region')}' - Total: {region['counts']} ***")
                        else:
                            # Se o objeto saiu da região, remove do tracking para permitir recontagem se entrar novamente
                            if track_id in tracked_objects[region_idx]:
                                tracked_objects[region_idx].discard(track_id)
            else:
                if vid_frame_count % 30 == 0:
                    print(f"Frame {vid_frame_count}: Sem tracking disponível")
        else:
            if vid_frame_count % 30 == 0:
                print(f"Frame {vid_frame_count}: Nenhuma detecção encontrada")

        # Draw regions (Polygons/Rectangles)
        for region in counting_regions:
            region_label = str(region["counts"])
            region_color = region["region_color"]
            region_text_color = region["text_color"]

            polygon_coordinates = np.array(region["polygon"].exterior.coords, dtype=np.int32)
            centroid_x, centroid_y = int(region["polygon"].centroid.x), int(region["polygon"].centroid.y)

            text_size, _ = cv2.getTextSize(
                region_label, cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.7, thickness=line_thickness
            )
            text_x = centroid_x - text_size[0] // 2
            text_y = centroid_y + text_size[1] // 2
            cv2.rectangle(
                frame,
                (text_x - 5, text_y - text_size[1] - 5),
                (text_x + text_size[0] + 5, text_y + 5),
                region_color,
                -1,
            )
            cv2.putText(
                frame, region_label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, region_text_color, line_thickness
            )
            cv2.polylines(frame, [polygon_coordinates], isClosed=True, color=region_color, thickness=region_thickness)

            # Desenhar círculos nos vértices para facilitar a seleção
            coords = list(region["polygon"].exterior.coords)[:-1]
            for pt in coords:
                cv2.circle(frame, (int(pt[0]), int(pt[1])), 7, (0, 0, 255), -1)

        if view_img:
            if vid_frame_count == 1:
                cv2.namedWindow("Ultralytics YOLO Region Counter Movable")
                cv2.setMouseCallback("Ultralytics YOLO Region Counter Movable", mouse_callback)
            cv2.imshow("Ultralytics YOLO Region Counter Movable", frame)

        if save_img:
            video_writer.write(frame)




        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


    del vid_frame_count
    video_writer.release()
    videocapture.release()
    cv2.destroyAllWindows()
    # Salvar regiões ao sair
    save_regions()

    # Log final detalhado
    print("\n" + "="*60)
    print("           RELATÓRIO FINAL DE DETECÇÃO")
    print("="*60)
    print(f"Total de pessoas únicas detectadas no vídeo: {len(all_detected_persons)}")
    print(f"IDs das pessoas detectadas: {sorted(list(all_detected_persons))}")
    print()
    
    total_pessoas_na_regiao = 0
    for i, region in enumerate(counting_regions):
        pessoas_na_regiao = len(tracked_objects.get(i, set()))
        total_pessoas_na_regiao += region.get('counts', 0)
        print(f"Região {i} - '{region.get('name', 'Region')}':")
        print(f"  • Pessoas que passaram pela região: {region.get('counts', 0)}")
        if i in tracked_objects:
            print(f"  • IDs das pessoas que passaram: {sorted(list(tracked_objects[i]))}")
        else:
            print(f"  • IDs das pessoas que passaram: []")
        print()
    
    print(f"RESUMO:")
    print(f"  • Total de pessoas detectadas no vídeo: {len(all_detected_persons)}")
    print(f"  • Total de pessoas que passaram pelas regiões: {total_pessoas_na_regiao}")
    print(f"  • Pessoas que NÃO passaram pelas regiões: {len(all_detected_persons) - len(set().union(*tracked_objects.values()) if tracked_objects else set())}")
    print("="*60)


def parse_opt() -> argparse.Namespace:
    """Parse command line arguments for the region counting application."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="yolov8n.pt", help="initial weights path")
    parser.add_argument("--device", default="", help="cuda device, i.e. 0 or 0,1,2,3 or cpu")
    parser.add_argument("--source", type=str, required=True, help="video file path")
    parser.add_argument("--view-img", action="store_true", help="show results")
    parser.add_argument("--save-img", action="store_true", help="save results")
    parser.add_argument("--exist-ok", action="store_true", help="existing project/name ok, do not increment")
    parser.add_argument("--classes", nargs="+", type=int, default=[0], help="filter by class: --classes 0, or --classes 0 2 3 (default: [0] = persons only)")
    parser.add_argument("--line-thickness", type=int, default=2, help="bounding box thickness")
    parser.add_argument("--track-thickness", type=int, default=2, help="Tracking line thickness")
    parser.add_argument("--region-thickness", type=int, default=4, help="Region thickness")
    parser.add_argument("--skip-frames", type=int, default=1, help="Process every N frames (1=all frames, 2=every other frame, etc.)")
    parser.add_argument("--batch-size", type=int, default=1, help="Number of frames to process in batch (experimental)")

    return parser.parse_args()



def main(options: argparse.Namespace) -> None:
    """Execute the main region counting functionality with the provided options."""
    try:
        run(**vars(options))
    except KeyboardInterrupt:
        print("\nInterrompido pelo usuário. Salvando regiões...")
        save_regions()
        print("Regiões salvas com sucesso.")


if __name__ == "__main__":
    opt = parse_opt()
    main(opt)
