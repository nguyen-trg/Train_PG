# Relationship Taxonomy v2 — Ground-truth-first

Quan hệ có hướng giữa entity_id trong cùng document. Graph xác định quan hệ trước khi sinh văn bản; evidence là câu template được chọn và render cùng source. `[]` nghĩa là graph không có quan hệ phù hợp, không dùng null cho record mới.

| Nhãn | Source types | Target types | Định nghĩa |
|---|---|---|---|
| HAS_DATE_OF_BIRTH | PERSON | DATE_OF_BIRTH | Ngày sinh được nêu của người |
| HAS_NATIONAL_ID | PERSON | NATIONAL_ID | Mã định danh cá nhân của người |
| HAS_ADDRESS | ORGANIZATION, PERSON | ADDRESS | Địa chỉ liên hệ của chủ thể |
| HAS_PHONE | ORGANIZATION, PERSON | PHONE | Số điện thoại liên hệ của chủ thể |
| HAS_EMAIL | ORGANIZATION, PERSON | EMAIL | Email của chủ thể |
| HAS_EMPLOYEE_ID | PERSON | EMPLOYEE_ID | Mã nhân viên của người |
| HAS_SALARY | PERSON | SALARY | Mức lương công việc của người |
| HAS_BANK_ACCOUNT | ORGANIZATION, PERSON | BANK_ACCOUNT | Tài khoản ngân hàng thuộc chủ thể |
| HAS_CREDIT_CARD | PERSON | CREDIT_CARD | Thẻ thanh toán của người |
| EMPLOYED_BY | PERSON | ORGANIZATION | Người làm việc cho tổ chức |
| WORKS_ON | ORGANIZATION, PERSON | PROJECT | Chủ thể tham gia dự án |
| PROJECT_OF | PROJECT | ORGANIZATION | Dự án thuộc tổ chức |
| HAS_USERNAME | PERSON | USERNAME | Tên đăng nhập được cấp cho người |
| HAS_PASSWORD | USERNAME | PASSWORD | Mật khẩu của tài khoản đăng nhập |
| HAS_API_KEY | PROJECT | API_KEY | Khóa API của dự án |
| HAS_IP_ADDRESS | PROJECT | IP_ADDRESS | Địa chỉ IP được sử dụng bởi dự án |
| HAS_MEDICAL_RECORD | PERSON | MEDICAL_RECORD_ID | Mã bệnh án của bệnh nhân |
| HAS_DIAGNOSIS | MEDICAL_RECORD_ID, PERSON | DIAGNOSIS | Chẩn đoán ghi cho người hoặc hồ sơ |
| PRESCRIBED_MEDICATION | MEDICAL_RECORD_ID, PERSON | MEDICATION | Thuốc được kê cho người hoặc ghi trong hồ sơ |
| HAS_TEST_RESULT | MEDICAL_RECORD_ID, PERSON | MEDICAL_TEST_RESULT | Kết quả xét nghiệm của người hoặc hồ sơ |

## Annotation guidelines

- Chỉ quan hệ được diễn đạt trong văn bản, không suy ra từ cùng câu/cùng số thứ tự. Không dùng kiến thức ngoài văn bản hoặc suy diễn y khoa.
- Giữ đúng hướng source→target theo bảng; không tạo inverse ngầm; self-reference và triple trùng bị loại.
- Evidence phải là chuỗi nguyên văn trong source; hỗ trợ cả hai đầu qua mentions hoặc coreference rõ. Phiên bản deterministic bảo thủ yêu cầu cả hai mention nằm trong evidence; quan hệ xuyên câu có thể bị reject dù đúng ngữ nghĩa, cần mở rộng evidence có spans nhiều câu trước khi dùng chính thức.
- Không gán quan hệ đã phủ định hoặc chỉ là giả định. Hard negatives phải nói rõ các giá trị độc lập. Alias phải được graph chỉ định, không hợp nhất chỉ vì cùng chuỗi.
- Ví dụ đúng: “An làm việc tại Mây” → PERSON EMPLOYED_BY ORGANIZATION. Sai: ORGANIZATION EMPLOYED_BY PERSON, hoặc hai tên ở hai mục độc lập rồi suy ra quan hệ lao động.
- Với mỗi nhãn trong bảng: ví dụ đúng là source được mô tả rõ có thuộc tính/quyền sở hữu/tham gia target đúng định nghĩa; ví dụ sai là đảo hướng, thay target bằng loại khác, hoặc bỏ từ khẳng định quan hệ. Bộ test đi qua schema/type và semantic review riêng.
- HAS_PASSWORD có source USERNAME, không tự gán cho PERSON. PROJECT_OF có source PROJECT. HAS_DIAGNOSIS/PRESCRIBED_MEDICATION/HAS_TEST_RESULT có thể xuất phát từ MEDICAL_RECORD_ID khi chưa có tên bệnh nhân; không suy ra quan hệ điều trị giữa thuốc và bệnh chỉ do đồng xuất hiện.

## Master và downstream

Master chứa evidence source và giá trị gốc giả lập, chỉ dùng nội bộ. SFT completion có entity IDs, spans, type, action, token và edges; không có literal mentions, canonical values, aliases hoặc raw evidence. Policy thử nghiệm chỉ quy định TOKENIZE/KEEP theo type và giữ nguyên quan hệ ngoài phần bị thay; không phải enterprise privacy policy đã nghiệm thu. Policy cấm tiết lộ một loại quan hệ chưa được hỗ trợ: phải reject/escalate trước production, không tự giữ hoặc xóa quan hệ.

Bảy nhãn v1 vẫn được đọc để giữ regression fixtures; graph mới chỉ sinh 20 nhãn v2, không tự migrate dữ liệu cũ. Nguồn thiết kế: đặc tả dự án và mô hình evidence/entity-level của [DocRED](https://aclanthology.org/P19-1074/); không lấy dữ liệu cá nhân từ bộ đó.

## Ví dụ gán nhãn cho từng loại

Các ví dụ là ký hiệu minh họa, không phải dữ liệu train.

| Loại | Ví dụ đúng | Ví dụ sai |
|---|---|---|
| HAS_DATE_OF_BIRTH | <PERSON> sinh ngày <DATE_OF_BIRTH>. → PERSON → DATE_OF_BIRTH | Cùng câu trên nhưng đảo nhãn thành DATE_OF_BIRTH → PERSON; hoặc hai giá trị ở hai mục độc lập mà vẫn gán quan hệ |
| HAS_NATIONAL_ID | Mã định danh cá nhân của <PERSON> là <NATIONAL_ID>. → PERSON → NATIONAL_ID | Cùng câu trên nhưng đảo nhãn thành NATIONAL_ID → PERSON; hoặc hai giá trị ở hai mục độc lập mà vẫn gán quan hệ |
| HAS_ADDRESS | Địa chỉ liên hệ của <ORGANIZATION> là <ADDRESS>. → ORGANIZATION → ADDRESS | Cùng câu trên nhưng đảo nhãn thành ADDRESS → ORGANIZATION; hoặc hai giá trị ở hai mục độc lập mà vẫn gán quan hệ |
| HAS_PHONE | Số điện thoại của <ORGANIZATION> là <PHONE>. → ORGANIZATION → PHONE | Cùng câu trên nhưng đảo nhãn thành PHONE → ORGANIZATION; hoặc hai giá trị ở hai mục độc lập mà vẫn gán quan hệ |
| HAS_EMAIL | Email của <ORGANIZATION> là <EMAIL>. → ORGANIZATION → EMAIL | Cùng câu trên nhưng đảo nhãn thành EMAIL → ORGANIZATION; hoặc hai giá trị ở hai mục độc lập mà vẫn gán quan hệ |
| HAS_EMPLOYEE_ID | Mã nhân viên của <PERSON> là <EMPLOYEE_ID>. → PERSON → EMPLOYEE_ID | Cùng câu trên nhưng đảo nhãn thành EMPLOYEE_ID → PERSON; hoặc hai giá trị ở hai mục độc lập mà vẫn gán quan hệ |
| HAS_SALARY | Mức lương của <PERSON> là <SALARY>. → PERSON → SALARY | Cùng câu trên nhưng đảo nhãn thành SALARY → PERSON; hoặc hai giá trị ở hai mục độc lập mà vẫn gán quan hệ |
| HAS_BANK_ACCOUNT | Tài khoản ngân hàng của <ORGANIZATION> là <BANK_ACCOUNT>. → ORGANIZATION → BANK_ACCOUNT | Cùng câu trên nhưng đảo nhãn thành BANK_ACCOUNT → ORGANIZATION; hoặc hai giá trị ở hai mục độc lập mà vẫn gán quan hệ |
| HAS_CREDIT_CARD | Thẻ thanh toán của <PERSON> mang số <CREDIT_CARD>. → PERSON → CREDIT_CARD | Cùng câu trên nhưng đảo nhãn thành CREDIT_CARD → PERSON; hoặc hai giá trị ở hai mục độc lập mà vẫn gán quan hệ |
| EMPLOYED_BY | <PERSON> làm việc tại <ORGANIZATION>. → PERSON → ORGANIZATION | Cùng câu trên nhưng đảo nhãn thành ORGANIZATION → PERSON; hoặc hai giá trị ở hai mục độc lập mà vẫn gán quan hệ |
| WORKS_ON | <ORGANIZATION> tham gia dự án <PROJECT>. → ORGANIZATION → PROJECT | Cùng câu trên nhưng đảo nhãn thành PROJECT → ORGANIZATION; hoặc hai giá trị ở hai mục độc lập mà vẫn gán quan hệ |
| PROJECT_OF | Dự án <PROJECT> thuộc <ORGANIZATION>. → PROJECT → ORGANIZATION | Cùng câu trên nhưng đảo nhãn thành ORGANIZATION → PROJECT; hoặc hai giá trị ở hai mục độc lập mà vẫn gán quan hệ |
| HAS_USERNAME | Tên đăng nhập được cấp cho <PERSON> là <USERNAME>. → PERSON → USERNAME | Cùng câu trên nhưng đảo nhãn thành USERNAME → PERSON; hoặc hai giá trị ở hai mục độc lập mà vẫn gán quan hệ |
| HAS_PASSWORD | Mật khẩu giả lập của tên đăng nhập <USERNAME> là <PASSWORD>. → USERNAME → PASSWORD | Cùng câu trên nhưng đảo nhãn thành PASSWORD → USERNAME; hoặc hai giá trị ở hai mục độc lập mà vẫn gán quan hệ |
| HAS_API_KEY | Dự án <PROJECT> dùng khóa API giả lập <API_KEY>. → PROJECT → API_KEY | Cùng câu trên nhưng đảo nhãn thành API_KEY → PROJECT; hoặc hai giá trị ở hai mục độc lập mà vẫn gán quan hệ |
| HAS_IP_ADDRESS | Địa chỉ IP của dự án <PROJECT> là <IP_ADDRESS>. → PROJECT → IP_ADDRESS | Cùng câu trên nhưng đảo nhãn thành IP_ADDRESS → PROJECT; hoặc hai giá trị ở hai mục độc lập mà vẫn gán quan hệ |
| HAS_MEDICAL_RECORD | Mã hồ sơ bệnh án của <PERSON> là <MEDICAL_RECORD_ID>. → PERSON → MEDICAL_RECORD_ID | Cùng câu trên nhưng đảo nhãn thành MEDICAL_RECORD_ID → PERSON; hoặc hai giá trị ở hai mục độc lập mà vẫn gán quan hệ |
| HAS_DIAGNOSIS | Chẩn đoán ghi nhận cho <MEDICAL_RECORD_ID> là <DIAGNOSIS>. → MEDICAL_RECORD_ID → DIAGNOSIS | Cùng câu trên nhưng đảo nhãn thành DIAGNOSIS → MEDICAL_RECORD_ID; hoặc hai giá trị ở hai mục độc lập mà vẫn gán quan hệ |
| PRESCRIBED_MEDICATION | Thuốc được kê trong thông tin của <MEDICAL_RECORD_ID> là <MEDICATION>. → MEDICAL_RECORD_ID → MEDICATION | Cùng câu trên nhưng đảo nhãn thành MEDICATION → MEDICAL_RECORD_ID; hoặc hai giá trị ở hai mục độc lập mà vẫn gán quan hệ |
| HAS_TEST_RESULT | Kết quả xét nghiệm của <MEDICAL_RECORD_ID> là <MEDICAL_TEST_RESULT>. → MEDICAL_RECORD_ID → MEDICAL_TEST_RESULT | Cùng câu trên nhưng đảo nhãn thành MEDICAL_TEST_RESULT → MEDICAL_RECORD_ID; hoặc hai giá trị ở hai mục độc lập mà vẫn gán quan hệ |
