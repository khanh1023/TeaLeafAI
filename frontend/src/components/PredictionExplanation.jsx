import { Link } from 'react-router-dom';
import { ScanSearch, Info, ArrowRight } from 'lucide-react';
import { explainPrediction } from '../prediction-explanation.js';
import { DISEASE_BY_KEY } from '../diseases.js';

const percent = score => (score * 100).toLocaleString('vi-VN', { minimumFractionDigits: 1, maximumFractionDigits: 1 });

function ScoreBar({ item, selected = false }) {
  return <div className={`explanation-bar-row ${selected ? 'is-selected' : ''}`}>
    <div><span>{item.label}</span><strong>{percent(item.score)}%</strong></div>
    <div className="explanation-bar" aria-hidden="true"><i style={{ width: `${item.score * 100}%` }}/></div>
  </div>;
}

export default function PredictionExplanation({ results, comparison = false }) {
  const explained = results.map(({ name, result }) => ({ name, result, scores: explainPrediction(result) })).filter(item => item.scores);
  if (!explained.length) return null;
  const diseases = [...new Set(explained.map(item => item.scores.selected.key))].map(key => DISEASE_BY_KEY[key]).filter(Boolean);
  return <section className="panel prediction-explanation" data-testid="prediction-explanation" aria-labelledby="prediction-explanation-title">
    <div className="advice-heading">
      {comparison ? <ScanSearch size={25}/> : <span className="step-badge">03</span>}
      <div><h2 id="prediction-explanation-title">Tại sao AI đưa ra kết quả này?</h2>
        <p className="explanation-intro">AI đối chiếu đặc điểm hình ảnh của lá chè, như màu sắc, hình dạng và các vết đốm, với những mẫu lá đã được học.</p>
      </div>
    </div>
    {diseases.map(disease => <div className="explanation-reference" key={disease.key}>
      <h3>Dấu hiệu để đối chiếu: {disease.label}</h3>
      <ul className="disease-list">{disease.signs.map(sign => <li key={sign}>{sign}</li>)}</ul>
      <Link className="text-link" to={`/thu-vien/${disease.key}`}>Xem thông tin trong thư viện <ArrowRight size={16}/></Link>
    </div>)}
    <h3 className="explanation-scores-title">Cách AI đưa ra kết quả</h3>
    <p className="explanation-intro">AI cho điểm 8 nhóm lá chè và chọn nhóm có điểm cao nhất. Dưới đây là hai nhóm có điểm cao nhất của ảnh này.</p>
    <div className="explanation-results">
      {explained.map(({ name, result, scores: { selected, runnerUp } }) => <article key={name} className="explanation-score">
        {comparison && <h4>{name}</h4>}
        <p className="explanation-reason"><strong>{selected.label}</strong> được dự đoán với điểm <strong>{percent(selected.score)}%</strong>{runnerUp ? ', cao nhất trong 8 nhóm đã học.' : '.'}</p>
        <p className="explanation-bar-label">Nhóm được chọn</p>
        <ScoreBar item={selected} selected/>
        {runnerUp && <><p className="explanation-bar-label">Nhóm xếp thứ hai</p><ScoreBar item={runnerUp}/></>}
        {result.confidence < 0.7 && <p className="explanation-low">Kết quả chưa rõ. Bạn nên chụp lại lá ở nơi sáng hơn hoặc kiểm tra thêm tại vườn.</p>}
      </article>)}
    </div>
    <p className="notice explanation-note"><Info size={18}/><span>Những dấu hiệu trên giúp bạn tự kiểm tra lá, không phải dấu hiệu AI đã xác nhận có trong ảnh. Điểm dự đoán cao không có nghĩa là kết quả chắc chắn đúng.</span></p>
  </section>;
}
