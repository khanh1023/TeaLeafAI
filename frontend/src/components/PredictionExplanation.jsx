import { Link } from 'react-router-dom';
import { ScanSearch, Image as ImageIcon, BrainCircuit, ChartNoAxesCombined, Info, ArrowRight } from 'lucide-react';
import { explainPrediction } from '../prediction-explanation.js';
import { DISEASE_BY_KEY } from '../diseases.js';

const percent = score => (score * 100).toLocaleString('vi-VN', { minimumFractionDigits: 1, maximumFractionDigits: 1 });

export default function PredictionExplanation({ results, comparison = false }) {
  const explained = results.map(({ name, result }) => ({ name, result, scores: explainPrediction(result) })).filter(item => item.scores);
  if (!explained.length) return null;
  const disease = !comparison && DISEASE_BY_KEY[explained[0].scores.selected.key];
  const modelNames = explained.map(item => item.name).join(', ');
  return <section className="panel prediction-explanation" data-testid="prediction-explanation" aria-labelledby="prediction-explanation-title">
    <div className="advice-heading">
      {comparison ? <ScanSearch size={25}/> : <span className="step-badge">03</span>}
      <div><h2 id="prediction-explanation-title">AI dựa vào đâu để đưa ra kết quả?</h2>
        <p className="explanation-intro">Quy trình xử lý ảnh và căn cứ xếp hạng của {modelNames} trong lần phân tích này.</p>
      </div>
    </div>
    <div className="explanation-process">
      <article><ImageIcon size={23}/><h3>1. Tiền xử lý ảnh</h3><p>Đọc ảnh, chuyển sang hệ màu RGB và đưa về kích thước 224 × 224 pixel phù hợp với đầu vào mô hình.</p></article>
      <article><BrainCircuit size={23}/><h3>2. Trích xuất đặc trưng</h3><p>Các lớp tích chập học cách biểu diễn đặc điểm hình ảnh từ dữ liệu huấn luyện, chẳng hạn màu sắc, đường nét và kết cấu bề mặt lá.</p></article>
      <article><ChartNoAxesCombined size={23}/><h3>3. Phân loại và chọn kết quả</h3><p>Mô hình tính điểm cho 8 nhóm đã học và chọn nhóm có điểm cao nhất. Đây là điểm dự đoán, không phải tỷ lệ đúng đã được kiểm định cho ảnh này.</p></article>
    </div>
    <h3 className="explanation-scores-title">Căn cứ từ điểm dự đoán của ảnh này</h3>
    <div className="explanation-results">
      {explained.map(({ name, result, scores: { selected, runnerUp, margin } }) => <article key={name} className="explanation-score">
        {comparison && <h4>{name}</h4>}
        <dl>
          <div><dt>Nhóm được chọn</dt><dd>{selected.label} <strong>{percent(selected.score)}%</strong></dd></div>
          {runnerUp && <div><dt>Nhóm xếp thứ hai</dt><dd>{runnerUp.label} <strong>{percent(runnerUp.score)}%</strong></dd></div>}
          {margin !== null && <div><dt>Chênh lệch hai nhóm</dt><dd>{percent(margin)} điểm phần trăm</dd></div>}
        </dl>
        <p>{selected.label} được chọn vì có điểm đầu ra cao nhất{runnerUp ? ' trong các nhóm phân loại' : ''}.{result.confidence < 0.7 ? ' Điểm còn thấp; nên chụp lại ảnh rõ hơn hoặc đối chiếu thêm.' : ' Dù điểm cao, mô hình vẫn có thể dự đoán sai.'}</p>
      </article>)}
    </div>
    {disease && <div className="explanation-reference">
      <h3>Dấu hiệu có thể tự đối chiếu: {disease.label}</h3>
      <p>{disease.summary}</p>
      <Link className="text-link" to={`/thu-vien/${disease.key}`}>Xem dấu hiệu trong thư viện <ArrowRight size={16}/></Link>
    </div>}
    <p className="notice explanation-note"><Info size={18}/><span>Mô hình hiện chỉ trả về điểm phân loại, chưa chỉ ra vùng ảnh hay vết bệnh quyết định dự đoán. Các dấu hiệu trong thư viện là thông tin tham khảo để người dùng tự kiểm tra, không phải dấu hiệu AI đã xác nhận có trên ảnh.</span></p>
  </section>;
}
