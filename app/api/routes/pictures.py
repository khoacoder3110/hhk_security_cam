
from fastapi import APIRouter, Depends, File, Form, HTTPException, status, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from datetime import datetime, timezone
import os
import cv2
import numpy as np
from ultralytics import YOLO

from app.database import get_db
from app.models import ESP32_Devices, User, Pictures
from app.deps import get_current_user

router = APIRouter()

templates = Jinja2Templates(directory="app/templates")

PICTURES_DIR = os.path.join(
    os.path.dirname(__file__), "..", "static", "pictures"
)
os.makedirs(PICTURES_DIR, exist_ok=True)

# Load YOLO model từ thư mục gốc của project
BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
MODEL_PATH = os.path.join(BASE_DIR, "yolo11n.pt")

model = YOLO(MODEL_PATH)

# Ngưỡng độ tin cậy khi nhận diện người
CONFIDENCE_THRESHOLD = 0.5


@router.get('/picture', response_class=HTMLResponse)
def picture_page(
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    pictures = (
        db.query(Pictures, ESP32_Devices)
        .join(ESP32_Devices, Pictures.deviceID == ESP32_Devices.deviceID)
        .filter(ESP32_Devices.username == current_user.username)
        .order_by(Pictures.time)
        .all()
    )

    return templates.TemplateResponse(
        request,
        "pictures/index.html",
        {
            "user": current_user.username,
            "pictures": pictures,
            "request": request
        }
    )


@router.get('/picture/detail/{pictureName}', response_class=HTMLResponse)
def picture_detail_page(
    request: Request,
    pictureName: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    result = (
        db.query(Pictures, ESP32_Devices)
        .join(ESP32_Devices, Pictures.deviceID == ESP32_Devices.deviceID)
        .filter(
            ESP32_Devices.username == current_user.username,
            Pictures.pictureName == pictureName
        )
        .first()
    )

    if not result:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Picture not found"
        )

    picture, device = result

    return templates.TemplateResponse(
        request,
        "pictures/detail.html",
        {
            "user": current_user.username,
            "picture": picture,
            "device": device,
            "request": request
        }
    )


# ESP32 gửi ảnh lên endpoint này
@router.post("/picture/upload")
def add_picture(
    file: UploadFile = File(...),
    macaddr: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db),
):
    macaddr_filename = macaddr.upper().replace(":", "-")

    device = (
        db.query(ESP32_Devices)
        .filter(ESP32_Devices.macaddr == macaddr)
        .first()
    )

    if not device:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Device not found."
        )

    user = db.query(User).filter(
        User.username == device.username
    ).first()

    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found."
        )

    if device.password != password:
        device.syncstatus = "desynced"
        db.commit()

        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Incorrect password."
        )

    # Đọc ảnh ESP32 gửi lên
    image_bytes = file.file.read()

    # Chuyển dữ liệu ảnh sang định dạng OpenCV
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image."
        )

    # YOLO chỉ tìm đối tượng person (class 0)
    results = model.predict(
        source=image,
        classes=[0],
        conf=CONFIDENCE_THRESHOLD,
        verbose=False
    )

    boxes = results[0].boxes
    has_person = boxes is not None and len(boxes) > 0

    # Không phát hiện người: bỏ qua, không lưu ảnh và database
    if not has_person:
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "message": "No person detected. Image ignored.",
                "person_detected": False
            }
        )

    # Có người: lưu ảnh và tạo bản ghi database
    now = datetime.now(timezone.utc)

    new_filename = (
        f"{macaddr_filename}_{now.strftime('%Y%m%d%H%M%S%f')}.jpeg"
    )

    file_path = os.path.join(PICTURES_DIR, new_filename)

    with open(file_path, "wb") as buffer:
        buffer.write(image_bytes)

    picture = Pictures(
        pictureName=new_filename,
        deviceID=device.deviceID,
        time=now,
    )

    db.add(picture)

    # Chỉ bật cảnh báo khi phát hiện người
    user.warning = "on"

    db.commit()
    db.refresh(picture)

    max_confidence = max(
        float(box.conf[0]) for box in boxes
    )

    return JSONResponse(
        status_code=status.HTTP_201_CREATED,
        content={
            "message": "Person detected. Picture saved.",
            "person_detected": True,
            "confidence": round(max_confidence * 100, 2),
            "pictureName": picture.pictureName,
            "deviceID": picture.deviceID,
            "time": picture.time.isoformat(),
        },
    )
