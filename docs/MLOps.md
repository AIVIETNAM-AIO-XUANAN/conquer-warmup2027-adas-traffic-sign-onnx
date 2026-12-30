# MLOps trên AWS cho Computer Vision

**Nguồn tham khảo:**

1. [Architecting MLOps for Computer Vision using AWS SageMaker](https://dev.to/aws-builders/architecting-mlops-for-computer-vision-using-aws-sagemaker-1j6g)
2. [Mastering MLOps: Architect Scalable Machine Learning Operations on AWS](https://aws.amazon.com/cn/video/watch/0ed9d2d9b05/)
3. [Tổng hợp workshop hướng dẫn chi tiết thực hành từ cơ bản đến nâng cao](https://docs.google.com/spreadsheets/d/1WAbtT1jKL6cUbkQSz0y_wsjK-lx-S-oJ2XD3AqMo27s/edit?gid=0#gid=0)
4. [Tài liệu cảu AIO về triển khai hệ thống AI lên AWS](https://drive.google.com/file/d/1TVq8fuR12i3-U7-IitYGs0oRhEEHCCZI/view?usp=sharing)
5. [Amazon Sagemaker AI MLOps](https://catalog.workshops.aws/mlops-from-idea-to-production/en-US#workshop-content)

---

## 1. Nguyên tắc côt lõi của MLOps

<details>
  <summary><b>4 nguyên tắc:</b></summary>
  
1. **Quản lý phiên bản:** Theo dõi mọi thay đổi của code, dữ liệu, nhãn và mô hình.
2. **Tự động hóa:** Gom tiền xử lý, huấn luyện, đánh giá và đóng gói thành pipeline chạy lặp lại được.
3. **Liên tục (CT/CD):** Tự động huấn luyện lại và triển khai khi có dữ liệu hoặc code mới.
4. **Kiểm duyệt mô hình:** Chỉ đưa vào chạy thật khi đạt ngưỡng chất lượng (Top-1, Macro-F1, parity…).

</details>

---

## 2. Phân tích áp dụng vào dự án

| Giai đoạn          | Hướng SageMaker           | Hướng gọn nhẹ cho dự án                | Mục tiêu chính                       |
| :----------------- | :------------------------ | :------------------------------------- | :----------------------------------- |
| **Dữ liệu**        | S3 + Ground Truth         | **S3** (DVC) + `configs/data/`         | Khóa phiên bản data & calibration    |
| **Train & Export** | SageMaker Training        | PyTorch → **ONNX FP32**                | Đồng bộ tham số qua `params.yaml`    |
| **Quantization**   | Kiểm duyệt trước Registry | **INT8** + kiểm tra parity             | Chặn mô hình nếu lệch vượt ngưỡng    |
| **CI/CD**          | CodePipeline + CDK        | **GitHub Actions + Docker + ECR**      | Chạy test, parity gate trước khi tag |
| **Serving**        | Endpoints / Greengrass    | FastAPI / Streamlit trên **ECS / EC2** | Đo độ trễ p50/p95, RAM trên CPU      |
| **Giám sát**       | EventBridge + Monitor     | **CloudWatch**                         | Theo dõi lỗi, độ trễ và drift cơ bản |

---

## 4. Luồng chạy tham khảo

```text
GitHub (push/tag)
  -> GitHub Actions: lint, test, kiểm tra parity (FP32 vs INT8)
  -> DVC + S3: đồng bộ data/ & models/
  -> Docker + ECR: đóng gói môi trường chạy
  -> ECS / EC2: chạy FastAPI (ONNX Runtime INT8)
  -> CloudWatch: theo dõi latency, RAM, lỗi
```

---

## 5. Việc cần làm tiếp

- [ ] Dùng **IAM Role (OIDC)** cho GitHub Actions thay vì access key tĩnh.
- [ ] Chốt ngưỡng **parity** và **SLA độ trễ** trong `docs/quantization-notes.md`.
- [ ] Bật **S3 Lifecycle** dọn checkpoint cũ và gắn tag rõ `onnx-fp32` / `onnx-int8`.
- [ ] So sánh ngắn **Edge runtime** và **Cloud endpoint** trong báo cáo tổng kết.
