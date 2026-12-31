<div align="center">
  <img src="./assets/readme/thumbnail.svg" alt="Banner Real-Time Edge Traffic Sign Classification System" width="100%" />
</div>

<div align="center">

<p style="font-style: italic">Truy cập nhanh báo cáo kỹ thuật, video demo, phân công sprint và bản POC trước khi đi vào chi tiết hệ thống</p>

  <a href="https://github.com/AIVIETNAM-AIO-XUANAN/conquer-warmup2027-adas-traffic-sign-onnx">
    <img src="./assets/readme/docs.svg" alt="Báo cáo kỹ thuật" width="2%" valign="middle" /> Báo cáo kỹ thuật
  </a>
  &nbsp;&nbsp;
  <a href="https://github.com/AIVIETNAM-AIO-XUANAN/conquer-warmup2027-adas-traffic-sign-onnx">
    <img src="./assets/readme/youtube.svg" alt="Youtube" width="2%" valign="middle" /> Youtube
  </a>
  &nbsp;&nbsp;
  <a href="https://github.com/AIVIETNAM-AIO-XUANAN/conquer-warmup2027-adas-traffic-sign-onnx">
    <img src="./assets/readme/jira.svg" alt="Phân công" width="2%" valign="middle" /> Phân công
  </a>
  &nbsp;&nbsp;
  <a href="https://github.com/AIVIETNAM-AIO-XUANAN/conquer-warmup2027-adas-traffic-sign-onnx">
    <img src="./assets/readme/demo.svg" alt="Link POC" width="2%" valign="middle" /> Link POC
  </a>

<h2 style="margin-top: 25px;">"Phát triển hệ thống phân loại biển báo giao thông theo thời gian thực cùng quy trình MLOps trên AWS có khả năng tái lập, đồng bộ từ tiền xử lý dữ liệu, huấn luyện, đánh giá độ bền vững đến đóng gói và giám sát suy luận"</h2>

</div>

## 01. Mục lục

Điều hướng nhanh đến từng phần chính:

- [01. Mục lục](#01-mục-lục)
- [02. Tổng quan và điểm nổi bật](#02-tổng-quan-và-điểm-nổi-bật)
- [03. Công nghệ sử dụng](#03-công-nghệ-sử-dụng)
- [04. Kiến trúc và luồng xử lý](#04-kiến-trúc-và-luồng-xử-lý)
- [05. Cấu trúc thư mục](#05-cấu-trúc-thư-mục)
- [06. Kết quả và Benchmark](#06-kết-quả-và-benchmark)
- [07. Cài đặt và triển khai thủ công](#07-cài-đặt-và-triển-khai-thủ-công)
- [08. Cài đặt và triển khai với Docker](#08-cài-đặt-và-triển-khai-với-docker)
- [09. Thành viên](#09-thành-viên)
- [10. Giấy phép, đóng góp và ghi nhận](#10-giấy-phép-đóng-góp-và-ghi-nhận)

---

## 02. Tổng quan và điểm nổi bật

Phần này giới thiệu phạm vi bài toán phân loại biển báo giao thông thời gian thực và các tiêu chí kỹ thuật cốt lõi mà hệ thống hướng tới trước khi đi sâu vào kiến trúc.

<details>
  <summary><b>Tổng quan</b></summary>

- **Phạm vi bài toán:** Phát triển hệ thống phân loại biển báo giao thông theo thời gian thực cho ngữ cảnh ADAS, tập trung vào giai đoạn phân loại ảnh crop sau bước detection (không bao gồm object detection end-to-end, điều khiển phần cứng xe hay suy luận ngữ cảnh biển ghép).
- **Mục tiêu vận hành:** Kết hợp quy trình **MLOps trên AWS** có khả năng tái lập, đồng bộ từ tiền xử lý dữ liệu, huấn luyện, đánh giá độ bền vững đến đóng gói và giám sát suy luận.
- **Định hướng R&D:** So sánh các kiến trúc nền tảng (như Baseline CNN, MobileNetV3, EfficientNet-B0, ResNet18) và tối ưu suy luận cho thiết bị biên.

</details>

<details>
  <summary><b>Điểm nổi bật</b></summary>

- **Tối ưu suy luận thời gian thực:** Chuyển đổi mô hình sang ONNX và lượng tử hóa **INT8** nhằm giảm dung lượng, mức tiêu thụ RAM và độ trễ p50/p95 trên thiết bị biên.
- **Kiểm soát sai lệch lượng tử hóa:** Thiết lập bước kiểm tra parity (cosine similarity / KL divergence giữa FP32 và INT8) trước khi chấp nhận artifact.
- **Đánh giá độ bền vững (Robustness):** Kiểm thử riêng với motion blur, ánh sáng yếu (low-light), mưa/sương mù và sự mất cân bằng lớp.
- **MLOps trên AWS có khả năng tái lập:** Đồng bộ cấu hình YAML, DVC/S3, GitHub Actions, Docker/ECR và giám sát CloudWatch xuyên suốt vòng đời mô hình.

</details>

---

## 03. Công nghệ sử dụng

Tổng hợp các công nghệ chính được sử dụng xuyên suốt từ nghiên cứu mô hình, tối ưu hóa biên đến vận hành MLOps trên hạ tầng đám mây:

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/ONNX_Runtime-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
</p>
<p align="center">
  <img src="https://img.shields.io/badge/AWS-232F3E?style=for-the-badge&logo=amazonaws&logoColor=white" alt="AWS" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker" />
  <img src="https://img.shields.io/badge/DVC-945DD6?style=for-the-badge&logo=dvc&logoColor=white" alt="DVC" />
  <img src="https://img.shields.io/badge/GitHub_Actions-2088FF?style=for-the-badge&logo=githubactions&logoColor=white" alt="GitHub Actions" />
  <img src="https://img.shields.io/badge/Jira-0052CC?style=for-the-badge&logo=jirasoftware&logoColor=white" alt="Jira" />
</p>

---

## 04. Kiến trúc và luồng xử lý

Phần này trình bày kiến trúc điện toán đám mây và luồng xử lý cốt lõi, qua đó làm rõ bức tranh tổng thể về hạ tầng và dữ liệu của dự án.

<details>
  <summary><b>Kiến trúc hạ tầng điện toán đám mây</b></summary>
  Hình ảnh kiến trúc
</details>

<details>
  <summary><b>Luồng xử lý</b></summary>
  Hình ảnh luồng xử lý
</details>

## 05. Cấu trúc thư mục

<details>
  <summary><b>Xem cây thư mục</b></summary>

```text
conquer-warmup2027-adas-traffic-sign-onnx/
├── .github/workflows/       # CI lint/test, ONNX parity gate, docs check
├── assets/                  # Thumbnail, SVG icons, sơ đồ, biểu đồ, GIF
├── configs/                 # Cấu hình data, model, train, export (YAML)
├── data/                    # Không đẩy lên Github
├── docs/                    # Bài viết nghiên cứu, báo cáo & tài liệu của nhóm
├── models/                  # Không đẩy lên Github
├── notebooks/               # EDA, kiểm tra CLAHE, phân tích lỗi top-k
├── scripts/                 # Chuẩn bị data, calibration, benchmark edge
├── src/traffic_sign_adas/   # Package lõi (data, models, training, quantization, inference, serving)
├── tests/                   # Unit test & contract test
├── dvc.yaml                 # Pipeline MLOps
├── params.yaml              # Tham số đồng bộ
└── Dockerfile
```

> Lưu ý: `data/` và `models/` nằm trong `.gitignore` vì file `dataset/weights` rất nặng và đổi liên tục; nhóm đồng bộ qua `DVC/Amazon S3` thay vì lưu trực tiếp trên **GitHub**.

</details>

## 06. Kết quả và Benchmark

Ghi lời dẫn...

<details>
  <summary><b>Kết quả</b></summary>

| Phiên bản mô hình       | Top-1 Acc (%) | Macro-F1 | Độ trễ p50 (ms) | Độ trễ p95 (ms) | Dung lượng (MB) |
| :---------------------- | :-----------: | :------: | :-------------: | :-------------: | :-------------: |
| PyTorch FP32 (Baseline) |       —       |    —     |        —        |        —        |        —        |
| ONNX FP32               |       —       |    —     |        —        |        —        |        —        |
| ONNX INT8 (Mục tiêu)    |       —       |    —     |        —        |        —        |        —        |

</details>

<details>
  <summary><b>Biểu đồ</b></summary>

Đặt biểu đồ so sánh

</details>

---

## 07. Cài đặt và triển khai thủ công

Dành cho việc chạy thực nghiệm, kiểm thử mô hình hoặc phát triển cục bộ bằng môi trường ảo Python. Mở từng bước bên dưới để thực hiện lần lượt.

<details>
  <summary><b>Bước 1</b></summary>

Hướng dẫn

</details>

<details>
  <summary><b>Bước 2</b></summary>

Hướng dẫn

</details>

<details>
  <summary><b>Bước 3</b></summary>

Hướng dẫn

</details>

<details>
  <summary><b>Bước 4</b></summary>

Hướng dẫn

</details>

---

## 08. Cài đặt và triển khai với Docker

Lựa chọn khuyến nghị khi cần đóng gói đồng nhất môi trường CPU runtime, dễ dàng triển khai lên máy biên hoặc đẩy image lên **Amazon ECR/ECS**. Mở từng bước bên dưới để thực hiện lần lượt.

<details>
  <summary><b>Bước 1</b></summary>

Hướng dẫn

</details>

<details>
  <summary><b>Bước 2</b></summary>

Hướng dẫn

</details>

<details>
  <summary><b>Bước 3</b></summary>

Hướng dẫn

</details>

<details>
  <summary><b>Bước 4</b></summary>

Hướng dẫn

</details>

---

## 09. Thành viên

<details>
  <summary><b>Thành viên tham gia phát triển</b></summary>

| Thành viên             | Mã  | Vai trò | GitHub                                                                |
| :--------------------- | :-- | :------ | --------------------------------------------------------------------- |
| **Lê Vũ Xuân An**      | F01 | Leader  | [AIVIETNAM-AIO-XUANAN](github.com/AIVIETNAM-AIO-XUANAN)               |
| **Võ Nguyễn Việt Đức** | F02 | Member  | [AIVIETNAM-AIO-DennisDuc](https://github.com/AIVIETNAM-AIO-DennisDuc) |
| **Nguyễn Quốc Huy**    | F03 | Member  | [AIVIETNAM-AIO-quochuy04](https://github.com/AIVIETNAM-AIO-quochuy04) |
| **Vy Trịnh**           | F04 | Member  | [AIVIETNAM-AIO-VyTrinh](https://github.com/AIVIETNAM-AIO-VyTrinh)     |

</details>

---

## 10. Giấy phép, đóng góp và ghi nhận

Thông tin về quyền sử dụng mã nguồn, quy trình gửi đóng góp và chương trình đồng hành cùng dự án.

<details>
  <summary><b>Giấy phép</b></summary>

- **Giấy phép mã nguồn:** Mã nguồn được phát hành theo [Apache-2.0](LICENSE) (kèm điều khoản cấp quyền sáng chế rõ ràng).
- **Phạm vi tách biệt:** Bộ dữ liệu, trọng số mô hình và tài sản bên thứ ba tuân theo điều khoản gốc tương ứng và không mặc định đi kèm giấy phép mã nguồn.

</details>

<details>
  <summary><b>Đóng góp &amp; Ghi nhận</b></summary>

- **Đóng góp &amp; Quy trình:** Hoan nghênh `Pull Request` và góp ý kỹ thuật. Vui lòng tạo nhánh riêng từ nhánh chính, giữ phạm vi thay đổi gọn gàng, kèm unit test / kiểm tra parity (nếu chỉnh sửa pipeline hoặc mô hình) và mô tả rõ môi trường kiểm thử.
- **Báo lỗi &amp; Trao đổi:** Vui lòng mở [Issue](https://github.com/AIVIETNAM-AIO-XUANAN/conquer-warmup2027-adas-traffic-sign-onnx/issues) kèm log, cấu hình và bước tái hiện khi gặp sự cố hoặc đề xuất cải tiến.
- **Ghi nhận:** Dự án được phát triển trong khuôn khổ chương trình **AIO Conquer Warmup 2027**.
</details>

---

<p align="center" style="font-style: italic">
  Nếu dự án này hữu ích với bạn, hãy dành một ⭐ <strong>Star</strong> cho repository để ủng hộ nhóm tiếp tục phát triển nhé!
</p>
