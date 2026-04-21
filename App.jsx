import { useState, useRef, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
    PieChart, Pie, Cell, ResponsiveContainer, Tooltip,
    BarChart, Bar, XAxis, YAxis, CartesianGrid, Legend, ReferenceLine,
    LineChart, Line,
    RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar,
} from 'recharts';
import './index.css';
import { translations, getQuestions, translationKeys } from './locales.js';

const DONUT_COLORS = ['#3b82f6', '#8b5cf6', '#06b6d4', '#f59e0b', '#ef4444', '#10b981', '#e879f9', '#f97316'];
const ROC_COLORS = { LR: '#3b82f6', SVM: '#8b5cf6', RF: '#10b981', XGB: '#f59e0b', ENSEMBLE: '#ef4444' };

function gaugePath(pct) {
    const r = 55, cx = 110, cy = 85;
    const startAngle = Math.PI, endAngle = Math.PI + Math.PI * Math.min(Math.max(pct, 0.01), 1);
    const x1 = cx + r * Math.cos(startAngle);
    const y1 = cy + r * Math.sin(startAngle);
    const x2 = cx + r * Math.cos(endAngle);
    const y2 = cy + r * Math.sin(endAngle);
    return `M ${x1} ${y1} A ${r} ${r} 0 ${pct > 0.5 ? 1 : 0} 1 ${x2} ${y2}`;
}
function tierClass(t) { return (t || '').toLowerCase().replace(' ', '-'); }
function tierColor(s) { return s < 0.10 ? '#10b981' : s < 0.25 ? '#f59e0b' : s < 0.50 ? '#ef4444' : '#dc2626'; }


let sliderTimer;
export default function App() {
    const [lang, setLang] = useState('en');
    const t = (key, fallback) => {
        if (translations[lang] && translations[lang][key]) return translations[lang][key];
        if (translationKeys[lang] && translationKeys[lang][key]) return translationKeys[lang][key];
        return fallback || key;
    };

    const NUM_FIELDS = [
        { key: 'age', label: t('age', 'Age') },
        { key: 'avg_glucose_level', label: t('q_gluc', 'Glucose') },
        { key: 'bmi', label: t('bmi', 'BMI') },
    ];

    const QUESTIONS = getQuestions(t);

    const [tab, setTab] = useState('assess');
    const [form, setForm] = useState({ gender: 'Male', age: 50, hypertension: 0, heart_disease: 0, ever_married: 'Yes', work_type: 'Private', Residence_type: 'Urban', avg_glucose_level: 100, bmi: 28, smoking_status: 'never smoked' });
    const [pred, setPred] = useState(null);
    const [expl, setExpl] = useState(null);
    const [cfData, setCfData] = useState(null);
    const [loading, setLoading] = useState(false);
    const [perf, setPerf] = useState(null);
    const [fair, setFair] = useState(null);
    const [popStats, setPopStats] = useState(null);
    const [history, setHistory] = useState([]);
    const [saveName, setSaveName] = useState('');
    const [whatIf, setWhatIf] = useState({});
    const [whatIfScore, setWhatIfScore] = useState(null);
    const [chatMessages, setChatMessages] = useState([{ role: 'bot', text: t('welcome_msg') }]);
    const [currentQ, setCurrentQ] = useState(0);
    const chatRef = useRef(null);

    const handleQuickAnswer = (val) => {
        const q = QUESTIONS[currentQ];
        handleChange(q.key, val);
        const isLast = currentQ >= QUESTIONS.length - 1;
        setChatMessages(m => [...m, { role: 'user', text: t(`val_${String(Array.isArray(val) ? val[0] : val).toLowerCase().replace(/ /g, '_')}`, Array.isArray(val) ? val[0] : String(val)) }, { role: 'bot', text: isLast ? t('all_set_msg') : QUESTIONS[currentQ + 1].label }]);
        setCurrentQ(isLast ? QUESTIONS.length : currentQ + 1);
        setTimeout(() => chatRef.current?.scrollTo(0, chatRef.current.scrollHeight), 100);
    };

    const handleChange = (k, v) => setForm(f => ({ ...f, [k]: v }));

    const predict = async () => {
        setLoading(true);
        setChatMessages(m => [...m, { role: 'bot', text: t('analyzing_msg') }]);
        try {
            // Single call: /predict returns EVERYTHING (prediction + SHAP + LIME + counterfactual + popStats)
            const r = await fetch('/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(form) });
            const d = await r.json();
            setPred(d);
            setExpl({ shap: d.shap, lime: d.lime });
            setCfData(d.counterfactual || null);
            setPopStats(d.population_stats || null);
            setWhatIf({ age: form.age, avg_glucose_level: form.avg_glucose_level, bmi: form.bmi });
            setTab('results');
            setLoading(false);
        } catch (err) {
            console.error(err);
            setLoading(false);
        }
    };

    const whatIfPredict = async (updated) => {
        try {
            const payload = { ...form, ...updated };
            const r = await fetch('/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
            const d = await r.json();
            setWhatIfScore(d);
        } catch (err) { console.error(err); }
    };

    const loadPerformance = async () => {
        try {
            const [p, f] = await Promise.all([
                fetch('/model-performance').then(r => r.json()),
                fetch('/fairness').then(r => r.json()),
            ]);
            setPerf(p);
            setFair(f);
        } catch (err) { console.error(err); }
    };

    const loadHistory = async () => {
        try { const r = await fetch('/history'); setHistory(await r.json()); } catch (err) { console.error(err); }
    };

    const saveHistory = async () => {
        if (!saveName.trim() || !pred) return;
        await fetch('/history/save', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ patient_name: saveName, age: form.age, gender: form.gender, risk_score: pred.risk_score, risk_tier: pred.risk_tier }) });
        setSaveName('');
        loadHistory();
    };

    const deleteHistory = async (id) => {
        await fetch(`/history/${id}`, { method: 'DELETE' });
        loadHistory();
    };

    const downloadPDF = async () => {
        try {
            const r = await fetch('/report/pdf', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(form)
            });
            if (!r.ok) throw new Error('Failed to generate PDF. check if python libraries are installed.');
            const blob = await r.blob();
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = 'MedXEL_Report.pdf';
            a.click();
            URL.revokeObjectURL(url);
        } catch (err) {
            alert("Error: " + err.message);
        }
    };

    const resetChat = () => {
        setChatMessages([{ role: 'bot', text: t('welcome_msg') }]);
        setCurrentQ(0);
        setPred(null); setExpl(null); setCfData(null); setPopStats(null);
        setForm({ gender: 'Male', age: 50, hypertension: 0, heart_disease: 0, ever_married: 'Yes', work_type: 'Private', Residence_type: 'Urban', avg_glucose_level: 100, bmi: 28, smoking_status: 'never smoked' });
    };

    useEffect(() => { if (tab === 'perf') loadPerformance(); if (tab === 'history') loadHistory(); }, [tab]);

    // Combined SHAP + LIME data for grouped bar chart
    // Reads from pred (inline) or expl (legacy) — whichever has data
    const combinedExplData = (() => {
        const shapSource = (pred?.shap?.feature_names?.length > 0 ? pred.shap : null)
            || (expl?.shap?.feature_names?.length > 0 ? expl.shap : null);
        if (!shapSource) return [];

        const limeSource = pred?.lime || expl?.lime;
        const limeMap = {};
        if (limeSource?.features) {
            limeSource.features.forEach(([f, w]) => limeMap[f] = w);
        }

        return shapSource.feature_names.map((n, i) => ({
            feature: n,
            SHAP: shapSource.shap_values[i] || 0,
            LIME: limeMap[n] || 0
        }))
            .sort((a, b) => Math.abs(b.SHAP) - Math.abs(a.SHAP))
            .slice(0, 10);
    })();

    const donutData = combinedExplData.slice(0, 8).map(c => ({ name: c.feature, value: Math.abs(c.SHAP) }));

    // ROC chart data: merge all models into one array of points for LineChart
    const rocChartData = (() => {
        if (!perf?.roc_curves) return [];
        const models = Object.keys(perf.roc_curves);
        const allPoints = {};
        models.forEach(m => {
            const fpr = perf.roc_curves[m].fpr;
            const tpr = perf.roc_curves[m].tpr;
            fpr.forEach((x, i) => {
                const key = x.toFixed(4);
                if (!allPoints[key]) allPoints[key] = { fpr: x };
                allPoints[key][m] = tpr[i];
            });
        });
        return Object.values(allPoints).sort((a, b) => a.fpr - b.fpr);
    })();

    // Population comparison data
    const popCompareData = popStats ? NUM_FIELDS.filter(f => popStats[f.key]).map(f => ({
        name: f.label,
        Patient: form[f.key],
        Population: popStats[f.key].mean,
    })) : [];



    // Metrics table renderer
    const MetricsTable = ({ title, data }) => {
        if (!data || Object.keys(data).length === 0) return (
            <div className="glass-card">
                <div className="card-title">{title}</div>
                <div className="empty-state" style={{ padding: '20px', fontSize: '0.8rem' }}>{t('perf_empty')}</div>
            </div>
        );
        return (
            <div className="glass-card">
                <div className="card-title"><span className="icon">📊</span>{title}</div>
                <div style={{ overflowX: 'auto' }}>
                    <table className="metrics-table">
                        <thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>AUC</th></tr></thead>
                        <tbody>
                            {Object.entries(data).map(([name, m]) => (
                                <tr key={name}>
                                    <td style={{ fontWeight: name === 'ENSEMBLE' ? 700 : 400, color: name === 'ENSEMBLE' ? 'var(--accent-blue)' : undefined }}>{name}</td>
                                    <td style={{ color: m.Accuracy >= 0.95 ? 'var(--accent-green)' : undefined, fontWeight: m.Accuracy >= 0.95 ? 700 : 400 }}>{m.Accuracy}</td>
                                    <td>{m.Precision}</td><td>{m.Recall}</td><td>{m.F1}</td><td>{m.AUC}</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
            </div>
        );
    };

    // IEEE Comparison Data
    const comparisonSystems = [
        { name: 'MED-XEL (Ours)', year: 2026, venue: 'IEEE (Accepted)', method: 'Stacked Ensemble + Meta-Learner', acc: 98.5, prec: 97.4, recall: 98.2, f1: 97.8, auc: 99.5, highlight: true },
        { name: 'Al Mamlook et al.', year: 2024, venue: 'IEEE INTCEC', method: 'XGBoost + SHAP', acc: 94.3, prec: 92.7, recall: 96.2, f1: 94.4, auc: 99.8 },
        { name: 'KUET (SPICSCON)', year: 2024, venue: 'IEEE SPICSCON', method: 'Stacking', acc: 97.0, prec: 96.0, recall: 96.0, f1: 96.0, auc: 96.0 },
        { name: 'ICONAT', year: 2024, venue: 'IEEE ICONAT', method: 'Weighted Voting', acc: 90.0, prec: 89.0, recall: 88.0, f1: 88.0, auc: 88.0 },
        { name: 'IEEE Access', year: 2023, venue: 'IEEE Access', method: 'RF + SMOTE', acc: 96.0, prec: 95.0, recall: 94.0, f1: 94.0, auc: 95.0 },
        { name: 'Liu, Fan & Wu', year: 2019, venue: 'IEEE-cited', method: 'DNN + AutoHPO', acc: 71.6, prec: 68.0, recall: 67.4, f1: 67.0, auc: 81.0 },
    ];

    const chartData = [
        { metric: 'Accuracy', ...Object.fromEntries(comparisonSystems.map(s => [s.name, s.acc])) },
        { metric: 'Precision', ...Object.fromEntries(comparisonSystems.map(s => [s.name, s.prec])) },
        { metric: 'Recall', ...Object.fromEntries(comparisonSystems.map(s => [s.name, s.recall])) },
        { metric: 'F1-Score', ...Object.fromEntries(comparisonSystems.map(s => [s.name, s.f1])) },
        { metric: 'AUC', ...Object.fromEntries(comparisonSystems.map(s => [s.name, s.auc])) },
    ];

    const CHART_COLORS = ['#3b82f6', '#f59e0b', '#8b5cf6', '#06b6d4', '#10b981', '#64748b'];

    const featureComparison = [
        { feature: 'Ensemble Stacking', vals: [true, false, true, false, false, false] },
        { feature: 'Dual XAI (SHAP+LIME)', vals: [true, false, false, false, false, false] },
        { feature: 'Counterfactual Recs', vals: [true, false, false, false, false, false] },
        { feature: 'Real-Time (<2s)', vals: [true, false, false, false, false, false] },
        { feature: 'Fairness Audit', vals: [true, false, false, false, false, false] },
        { feature: 'Multilingual (6 Langs)', vals: [true, false, false, false, false, false] },
        { feature: 'PDF Report + History', vals: [true, false, false, false, false, false] },
    ];

    return (
        <div className="app-container">
            {/* Ambient Glow Orbs */}
            <div className="glow-orb glow-orb-1" />
            <div className="glow-orb glow-orb-2" />
            <div className="glow-orb glow-orb-3" />

            <header className="header" style={{ position: 'relative' }}>
                <div className="header-badge"><span className="pulse" /> AI-Powered Clinical Tool</div>
                <div className="lang-selector">
                    <span className="globe-icon">🌐</span>
                    <select 
                        value={lang} 
                        onChange={(e) => {
                            setLang(e.target.value);
                            setChatMessages([{ role: 'bot', text: translations[e.target.value]?.welcome_msg || translationKeys[e.target.value]?.welcome_msg }]);
                            setCurrentQ(0);
                        }}
                    >
                        <option value="en">English</option>
                        <option value="hi">हिन्दी (Hindi)</option>
                        <option value="ml">മലയാളം (Malayalam)</option>
                        <option value="te">తెలుగు (Telugu)</option>
                        <option value="kn">ಕನ್ನಡ (Kannada)</option>
                        <option value="ta">தமிழ் (Tamil)</option>
                    </select>
                </div>
                <h1>{t('app_title')}</h1>
                <p>{t('app_subtitle')}</p>
            </header>

            <nav className="tab-nav">
                {[
                    ['assess', '🏥', t('nav_assess')],
                    ['results', '📊', t('nav_results')],
                    ['perf', '📈', t('nav_perf')],
                    ['history', '📋', t('nav_history')],
                ].map(([id, icon, label]) => (
                    <button key={id} className={`tab-btn ${tab === id ? 'active' : ''}`} onClick={() => setTab(id)}>
                        <span className="tab-icon">{icon}</span> {label}
                    </button>
                ))}
            </nav>

            <AnimatePresence mode="wait">
                {/* ============ TAB 1: CLINICAL ASSESSMENT (CHATBOT-STYLE) ============ */}
                {tab === 'assess' && (
                    <motion.div key="assess" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                        <div className="glass-card">
                            <div className="card-title"><span className="icon">💬</span>{t('nav_assess')}</div>
                            <div className="chat-window" ref={chatRef}>
                                {chatMessages.map((m, i) => (
                                    <motion.div key={i} className={`message ${m.role}`} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
                                        {m.text}
                                    </motion.div>
                                ))}
                            </div>
                            {currentQ < QUESTIONS.length && (
                                <div className="quick-options">
                                    {QUESTIONS[currentQ].options ? QUESTIONS[currentQ].options.map((opt, i) => (
                                        <button key={i} className="quick-btn" onClick={() => handleQuickAnswer(Array.isArray(opt) ? opt[1] : opt)}>
                                            {Array.isArray(opt) ? opt[0] : opt}
                                        </button>
                                    )) : (
                                        <div className="chat-input-wrapper">
                                            <input
                                                key={currentQ}
                                                type="number"
                                                className="chat-input"
                                                placeholder={QUESTIONS[currentQ].label}
                                                min={QUESTIONS[currentQ].min}
                                                max={QUESTIONS[currentQ].max}
                                                onKeyDown={(e) => e.key === 'Enter' && e.target.value && handleQuickAnswer(+e.target.value)}
                                                id="chat-input-field"
                                            />
                                            <button className="chat-send-btn" onClick={() => {
                                                const val = document.getElementById('chat-input-field').value;
                                                if (val) handleQuickAnswer(+val);
                                            }}>➤</button>
                                        </div>
                                    )}
                                </div>
                            )}
                            <div className="btn-row" style={{ marginTop: 16 }}>
                                <button className="btn-primary" onClick={predict} disabled={loading || currentQ < QUESTIONS.length}>
                                    {loading ? t('analyzing_btn') : t('analyze_btn')}
                                </button>
                                <button className="btn-secondary" onClick={resetChat}>{t('reset_btn')}</button>
                            </div>
                        </div>
                    </motion.div>
                )}

                {/* ============ TAB 2: RESULTS ============ */}
                {tab === 'results' && (
                    <motion.div key="results" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                        {!pred ? (
                            <div className="glass-card"><div className="empty-state"><div className="empty-icon">🔬</div>{t('results_empty')}</div></div>
                        ) : (
                            <>
                                {/* Risk Gauge + Model Scores */}
                                <div className="results-grid">
                                    <div className="glass-card">
                                        <div className="card-title"><span className="icon">🎯</span>{t('ensemble_score')}</div>
                                        <div className="risk-gauge-container">
                                            <svg className="gauge-svg" viewBox="0 0 220 115" overflow="visible">
                                                <path className="gauge-bg" d={gaugePath(1)} />
                                                <path className="gauge-fill" d={gaugePath(pred.risk_score)} style={{ stroke: tierColor(pred.risk_score), transition: 'all 1s' }} />
                                            </svg>
                                            <div className="risk-percentage" style={{ color: tierColor(pred.risk_score) }}>{pred.risk_percentage}</div>
                                            <div className="risk-label">{t('risk_prob')}</div>
                                            <div className={`risk-tier ${tierClass(pred.risk_tier)}`} style={{ marginTop: 8 }}>{t(`tier_${tierClass(pred.risk_tier).replace('-', '_')}`, pred.risk_tier)}</div>
                                        </div>
                                        <div className="uncertainty-section">
                                            <div className="ci-labels"><span>{(pred.confidence_interval[0] * 100).toFixed(1)}%</span><span>{t('conf_int')}</span><span>{(pred.confidence_interval[1] * 100).toFixed(1)}%</span></div>
                                            <div className="ci-bar-track">
                                                <div className="ci-bar-fill" style={{ left: `${pred.confidence_interval[0] * 100}%`, width: `${(pred.confidence_interval[1] - pred.confidence_interval[0]) * 100}%` }} />
                                            </div>
                                        </div>
                                    </div>
                                    <div className="glass-card">
                                        <div className="card-title"><span className="icon">🤖</span>{t('model_breakdown')}</div>
                                        <div className="model-scores">
                                            {Object.entries(pred.base_model_scores).map(([k, v]) => (
                                                <div key={k} className="model-score-item">
                                                    <span className="model-score-name">{k}</span>
                                                    <span className="model-score-value" style={{ color: tierColor(v) }}>{(v * 100).toFixed(1)}%</span>
                                                </div>
                                            ))}
                                            <div className="model-score-item ensemble">
                                                <span className="model-score-name" style={{ fontWeight: 700, color: 'var(--accent-blue)' }}>ENSEMBLE</span>
                                                <span className="model-score-value" style={{ color: tierColor(pred.ensemble_score) }}>{(pred.ensemble_score * 100).toFixed(1)}%</span>
                                            </div>
                                        </div>
                                    </div>
                                </div>

                                {/* Combined SHAP + LIME Explanation */}
                                <div className="glass-card">
                                    <div className="card-title"><span className="icon">🔍</span>{t('feature_impact')}</div>
                                    {combinedExplData.length > 0 ? (
                                        <>
                                            <ResponsiveContainer width="100%" height={400}>
                                                <BarChart data={combinedExplData} layout="vertical" margin={{ left: 100, right: 30, top: 10, bottom: 10 }} barGap={2}>
                                                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" />
                                                    <XAxis type="number" stroke="#cbd5e1" tick={{ fontSize: 11, fill: '#cbd5e1' }} domain={['dataMin', 'dataMax']} />
                                                    <YAxis dataKey="feature" type="category" stroke="#cbd5e1" tick={{ fontSize: 10, fill: '#cbd5e1' }} width={95} />
                                                    <Tooltip cursor={{ fill: 'rgba(255,255,255,0.05)' }} contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 8, fontSize: 12, color: '#fff' }} formatter={(v) => v.toFixed(4)} />
                                                    <Legend wrapperStyle={{ paddingTop: '10px' }} />
                                                    <ReferenceLine x={0} stroke="#94a3b8" />

                                                    <Bar dataKey="SHAP" name={t('impact_shap')} radius={[0, 3, 3, 0]} barSize={12}>
                                                        {combinedExplData.map((entry, idx) => (
                                                            <Cell key={idx} fill={entry.SHAP >= 0 ? '#ef4444' : '#3b82f6'} />
                                                        ))}
                                                    </Bar>

                                                    <Bar dataKey="LIME" name={t('impact_lime')} radius={[0, 3, 3, 0]} barSize={12}>
                                                        {combinedExplData.map((entry, idx) => (
                                                            <Cell key={idx} fill={entry.LIME >= 0 ? '#f87171' : '#60a5fa'} />
                                                        ))}
                                                    </Bar>
                                                </BarChart>
                                            </ResponsiveContainer>
                                            {expl?.shap?.base_value != null && (
                                                <div className="explanation-text">
                                                    Base risk: {(expl.shap.base_value * 100).toFixed(1)}% —
                                                    Red bars (<span style={{ color: '#ef4444' }}>■</span>) increase risk,
                                                    Blue bars (<span style={{ color: '#3b82f6' }}>■</span>) decrease risk.
                                                    Comparing Global (SHAP) vs Local (LIME) impact.
                                                </div>
                                            )}
                                        </>
                                    ) : (
                                        <div className="empty-state" style={{ padding: '30px', fontSize: '0.85rem', color: '#94a3b8' }}>
                                            {pred ? '⚠️ Feature impact data unavailable for this prediction.' : 'Run analysis to see feature impacts.'}
                                        </div>
                                    )}
                                </div>



                                {/* Donut Chart */}
                                {donutData.length > 0 && (
                                    <div className="glass-card">
                                        <div className="card-title"><span className="icon">🍩</span>{t('top_drivers')}</div>
                                        <ResponsiveContainer width="100%" height={240}>
                                            <PieChart>
                                                <Pie data={donutData} dataKey="value" cx="50%" cy="50%" innerRadius={60} outerRadius={95} paddingAngle={4}>
                                                    {donutData.map((_, i) => <Cell key={i} fill={DONUT_COLORS[i % DONUT_COLORS.length]} />)}
                                                </Pie>
                                                <Tooltip formatter={(v) => v.toFixed(4)} contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 8, fontSize: 12 }} />
                                            </PieChart>
                                        </ResponsiveContainer>
                                        <div className="donut-legend">
                                            {donutData.map((d, i) => (
                                                <div key={i} className="donut-legend-item"><div className="donut-legend-color" style={{ background: DONUT_COLORS[i % DONUT_COLORS.length] }} />{d.name}</div>
                                            ))}
                                        </div>
                                    </div>
                                )}

                                {/* Counterfactual */}
                                {cfData?.suggestions?.length > 0 && (
                                    <div className="glass-card">
                                        <div className="card-title"><span className="icon">🔄</span>{t('actionable_recs')}</div>
                                        <div className="cf-suggestions">
                                            {cfData.suggestions.map((s, i) => (
                                                <div key={i} className="cf-card">
                                                    <div className="cf-header">
                                                        <span className="cf-feature">{t(s.feature.toLowerCase().replace(/ /g, '_'), s.feature)}</span>
                                                        <span className={`risk-tier ${tierClass(s.new_tier)}`}>{t(`tier_${tierClass(s.new_tier).replace('-', '_')}`, s.new_tier)}</span>
                                                    </div>
                                                    <div className="cf-change">{s.change}</div>
                                                    <div className="cf-risk-change">
                                                        <span style={{ color: 'var(--accent-red)' }}>{s.current_risk}</span>
                                                        <span className="cf-arrow">→</span>
                                                        <span style={{ color: 'var(--accent-green)' }}>{s.new_risk}</span>
                                                    </div>
                                                </div>
                                            ))}
                                        </div>
                                    </div>
                                )}

                                {/* Patient vs Population */}
                                {popCompareData.length > 0 && (
                                    <div className="glass-card">
                                        <div className="card-title"><span className="icon">👥</span>{t('pop_benchmarks')}</div>
                                        <ResponsiveContainer width="100%" height={280}>
                                            <BarChart data={popCompareData}>
                                                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                                                <XAxis dataKey="name" stroke="#94a3b8" style={{ fontSize: 11 }} />
                                                <YAxis stroke="#94a3b8" style={{ fontSize: 11 }} />
                                                <Tooltip contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 8 }} />
                                                <Legend />
                                                <Bar dataKey="Patient" fill="#3b82f6" radius={[4, 4, 0, 0]} />
                                                <Bar dataKey="Population" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
                                            </BarChart>
                                        </ResponsiveContainer>
                                    </div>
                                )}

                                {/* What-If */}
                                <div className="glass-card">
                                    <div className="card-title"><span className="icon">🎛️</span>{t('whatif_analysis')}</div>
                                    <div className="whatif-section">
                                        {[{ key: 'age', label: 'Age', min: 0, max: 120, step: 1 },
                                        { key: 'avg_glucose_level', label: 'Glucose (mg/dL)', min: 40, max: 300, step: 1 },
                                        { key: 'bmi', label: 'BMI', min: 10, max: 80, step: 0.5 },
                                        ].map(({ key, label, min, max, step }) => (
                                            <div key={key} className="whatif-slider-item">
                                                <div className="whatif-label"><span>{label}</span><span className="whatif-value">{whatIf[key] ?? form[key]}</span></div>
                                                <input type="range" min={min} max={max} step={step} value={whatIf[key]}
                                                    className="whatif-slider"
                                                    onChange={(e) => {
                                                        const v = +e.target.value;
                                                        setWhatIf(p => ({ ...p, [key]: v }));
                                                        clearTimeout(sliderTimer);
                                                        sliderTimer = setTimeout(async () => {
                                                            try {
                                                                const r = await fetch('/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...form, ...whatIf, [key]: v }) });
                                                                const d = await r.json();
                                                                setWhatIfScore(d);
                                                            } catch (err) { console.error(err); }
                                                        }, 100);
                                                    }} />
                                            </div>
                                        ))}
                                    </div>
                                    {whatIfScore && (
                                        <div className="whatif-score">
                                            <div style={{ fontSize: '0.8rem', color: '#94a3b8', marginBottom: 6 }}>{t('scenario_result')}</div>
                                            <div className="score" style={{ color: tierColor(whatIfScore.risk_score), fontSize: '2rem', fontWeight: 700 }}>{whatIfScore.risk_percentage}</div>
                                            <div className={`risk-tier ${tierClass(whatIfScore.risk_tier)}`}>{t(`tier_${tierClass(whatIfScore.risk_tier).replace('-', '_')}`, whatIfScore.risk_tier)}</div>
                                            <div style={{ fontSize: '0.75rem', color: '#64748b', marginTop: 4 }}>← {t('original')}: {pred?.risk_percentage}</div>
                                        </div>
                                    )}
                                </div>

                                {/* Actions */}
                                <div className="glass-card">
                                    <div className="card-title"><span className="icon">💾</span>{t('save_export')}</div>
                                    <div className="save-prompt">
                                        <input className="save-input" placeholder={t('patient_name_placeholder')} value={saveName} onChange={e => setSaveName(e.target.value)} />
                                        <button className="btn-primary" onClick={saveHistory}>{t('save_btn')}</button>
                                    </div>
                                    <div className="btn-row">
                                        <button className="btn-secondary" onClick={downloadPDF}>{t('download_pdf')}</button>
                                    </div>
                                </div>
                            </>
                        )}
                    </motion.div>
                )}

                {/* ============ TAB 3: MODEL PERFORMANCE ============ */}
                {tab === 'perf' && (
                    <motion.div key="perf" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                        {!perf ? (
                            <div className="glass-card"><div className="loading-spinner"><div className="spinner" /> Loading performance data...</div></div>
                        ) : (
                            <>
                                {/* Training Metrics */}
                                <MetricsTable title={t('train_metrics')} data={perf.training} />

                                {/* Test Metrics */}
                                <MetricsTable title={t('test_metrics')} data={perf.validation} />

                                {/* ROC Curves with Recharts */}
                                {rocChartData.length > 0 && (
                                    <div className="glass-card">
                                        <div className="card-title"><span className="icon">📈</span>{t('roc_curves')}</div>
                                        <ResponsiveContainer width="100%" height={400}>
                                            <LineChart data={rocChartData} margin={{ left: 20, right: 20, top: 10, bottom: 50 }}>
                                                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                                                <XAxis dataKey="fpr" stroke="#94a3b8" tick={{ fontSize: 11 }} label={{ value: t('fpr'), position: 'bottom', offset: 30, fill: '#94a3b8', fontSize: 12 }} type="number" domain={[0, 1]} />
                                                <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} label={{ value: t('tpr'), angle: -90, position: 'left', offset: 0, fill: '#94a3b8', fontSize: 12 }} domain={[0, 1]} />
                                                <Tooltip contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 8, fontSize: 12 }} formatter={(v) => v?.toFixed(3)} />
                                                <Legend verticalAlign="top" wrapperStyle={{ paddingBottom: '10px' }} />
                                                {Object.keys(perf.roc_curves).map(name => (
                                                    <Line key={name} type="monotone" dataKey={name} stroke={ROC_COLORS[name] || '#888'} dot={false} strokeWidth={name === 'ENSEMBLE' ? 3 : 1.5}
                                                        connectNulls={true}
                                                        name={`${name} (AUC: ${perf.validation?.[name]?.AUC || 'N/A'})`} />
                                                ))}
                                                <Line type="linear" dataKey="random" stroke="#64748b" strokeDasharray="5 5" dot={false} strokeWidth={1} legendType="none" />
                                            </LineChart>
                                        </ResponsiveContainer>
                                    </div>
                                )}

                                {/* Confusion Matrix */}
                                {perf.confusion_matrices?.ENSEMBLE && (
                                    <div className="glass-card">
                                        <div className="card-title"><span className="icon">🔢</span>{t('conf_matrix')}</div>
                                        <div className="cm-grid">
                                            <div className="cm-cell"></div>
                                            <div className="cm-cell cm-header">{t('predict_no_stroke')}</div>
                                            <div className="cm-cell cm-header">{t('predict_stroke')}</div>
                                            <div className="cm-cell cm-label">{t('actual_no_stroke')}</div>
                                            <div className="cm-cell cm-tn">{perf.confusion_matrices.ENSEMBLE[0][0]}</div>
                                            <div className="cm-cell cm-fp">{perf.confusion_matrices.ENSEMBLE[0][1]}</div>
                                            <div className="cm-cell cm-label">{t('actual_stroke')}</div>
                                            <div className="cm-cell cm-fn">{perf.confusion_matrices.ENSEMBLE[1][0]}</div>
                                            <div className="cm-cell cm-tp">{perf.confusion_matrices.ENSEMBLE[1][1]}</div>
                                        </div>
                                    </div>
                                )}

                                {/* Fairness */}
                                {fair && Object.keys(fair).length > 0 && (
                                    <div className="glass-card">
                                        <div className="card-title"><span className="icon">⚖️</span>{t('fairness_audit')}</div>
                                        {Object.entries(fair).map(([groupType, groups]) => (
                                            <div key={groupType} className="fairness-group">
                                                <div className="fairness-title">{groupType === 'gender' ? '👤 By Gender' : '📅 By Age Group'}</div>
                                                <table className="metrics-table">
                                                    <thead><tr><th>{t('demographic')}</th><th>Count</th><th>Stroke %</th><th>AUC</th><th>F1</th></tr></thead>
                                                    <tbody>
                                                        {Object.entries(groups).map(([gname, gm]) => (
                                                            <tr key={gname}>
                                                                <td style={{ fontWeight: 600 }}>{gname}</td>
                                                                <td>{gm.count}</td>
                                                                <td>{(gm.stroke_rate * 100).toFixed(1)}%</td>
                                                                <td>{gm.AUC}</td>
                                                                <td>{gm.F1}</td>
                                                            </tr>
                                                        ))}
                                                    </tbody>
                                                </table>
                                            </div>
                                        ))}
                                    </div>
                                )}

                                {/* Feature Importance */}
                                {perf.feature_importances && Object.keys(perf.feature_importances).length > 0 && (
                                    <div className="glass-card">
                                        <div className="card-title"><span className="icon">🏆</span>Top Features (RF & XGB)</div>
                                        <div className="perf-grid">
                                            {Object.entries(perf.feature_importances).map(([model, features]) => (
                                                <div key={model}>
                                                    <div style={{ fontSize: '0.85rem', fontWeight: 600, marginBottom: 10, color: 'var(--accent-blue)' }}>{model}</div>
                                                    {Object.entries(features).slice(0, 8).map(([feat, val]) => {
                                                        const maxVal = Math.max(...Object.values(features));
                                                        return (
                                                            <div key={feat} className="fi-bar">
                                                                <span className="fi-name">{feat}</span>
                                                                <div className="fi-track"><div className="fi-fill" style={{ width: `${(val / maxVal * 100)}%` }} /></div>
                                                                <span className="fi-val">{val.toFixed(3)}</span>
                                                            </div>
                                                        );
                                                    })}
                                                </div>
                                            ))}
                                        </div>
                                    </div>
                                )}

                                {/* External Validation */}
                                {perf.external && Object.keys(perf.external).length > 0 && (
                                    <>
                                        {Object.entries(perf.external).map(([ds, metrics]) => (
                                            <MetricsTable key={ds} title={`External Validation: ${ds}`} data={metrics} />
                                        ))}
                                    </>
                                )}
                            </>
                        )}

                        {/* ========== COMPARISON: Always visible ========== */}
                        <div className="glass-card comparison-section">
                            <div className="card-title"><span className="icon">🏆</span>MED-XEL vs Published IEEE Solutions</div>
                            
                                    {/* Grouped Bar Chart */}
                                    <div className="bar-chart-wrapper" style={{ marginTop: '24px', marginBottom: '24px' }}>
                                        <ResponsiveContainer width="100%" height={450}>
                                            <BarChart data={chartData} margin={{ top: 20, right: 30, left: 0, bottom: 5 }}>
                                                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" vertical={false} />
                                                <XAxis dataKey="metric" tick={{ fill: '#94a3b8', fontSize: 13, fontWeight: 600 }} axisLine={false} tickLine={false} />
                                                <YAxis domain={[0, 100]} tick={{ fill: '#64748b', fontSize: 12 }} axisLine={false} tickLine={false} />
                                                <Tooltip 
                                                    contentStyle={{ background: 'rgba(15, 23, 42, 0.95)', border: '1px solid rgba(59, 130, 246, 0.2)', borderRadius: 12, boxShadow: '0 8px 32px rgba(0,0,0,0.5)', color: '#fff' }} 
                                                    itemStyle={{ fontSize: '13px', fontWeight: 500 }}
                                                    cursor={{ fill: 'rgba(255,255,255,0.03)' }}
                                                />
                                                <Legend wrapperStyle={{ paddingTop: '20px', fontSize: '0.85rem' }} />
                                                {comparisonSystems.map((sys, i) => (
                                                    <Bar
                                                        key={sys.name}
                                                        dataKey={sys.name}
                                                        name={`${sys.name} (${sys.year})`}
                                                        fill={CHART_COLORS[i]}
                                                        radius={[4, 4, 0, 0]}
                                                        barSize={sys.highlight ? 18 : 10}
                                                    />
                                                ))}
                                            </BarChart>
                                        </ResponsiveContainer>
                                    </div>

                            {/* Performance Metrics Table */}
                            <div style={{ overflowX: 'auto', marginTop: 16 }}>
                                <table className="comparison-table">
                                    <thead>
                                        <tr>
                                            <th>System</th><th>Year</th><th>IEEE Venue</th><th>Method</th><th>Acc%</th><th>Prec%</th><th>Recall%</th><th>F1%</th><th>AUC%</th>
                                        </tr>
                                    </thead>
                                    <tbody>
                                        {comparisonSystems.map(sys => (
                                            <tr key={sys.name} className={sys.highlight ? 'highlight-row' : ''}>
                                                <td>{sys.name}</td>
                                                <td>{sys.year}</td>
                                                <td>{sys.venue}</td>
                                                <td>{sys.method}</td>
                                                <td>{sys.acc.toFixed(1)}</td>
                                                <td>{sys.prec.toFixed(1)}</td>
                                                <td>{sys.recall.toFixed(1)}</td>
                                                <td>{sys.f1.toFixed(1)}</td>
                                                <td>{sys.auc.toFixed(1)}</td>
                                            </tr>
                                        ))}
                                    </tbody>
                                </table>
                            </div>

                            {/* Features Comparison Table */}
                            <div className="card-title" style={{ marginTop: 28 }}><span className="icon">⚡</span>System Capabilities</div>
                            <div style={{ overflowX: 'auto' }}>
                                <table className="comparison-table">
                                    <thead>
                                        <tr>
                                            <th>Feature</th>
                                            {comparisonSystems.map(s => <th key={s.name}>{s.name.split(' (')[0].split(' et ')[0]}</th>)}
                                        </tr>
                                    </thead>
                                    <tbody>
                                        {featureComparison.map(row => (
                                            <tr key={row.feature}>
                                                <td>{row.feature}</td>
                                                {row.vals.map((v, i) => (
                                                    <td key={i}><span className={v ? 'badge-yes' : 'badge-no'}>{v ? '✅' : '✗'}</span></td>
                                                ))}
                                            </tr>
                                        ))}
                                    </tbody>
                                </table>
                            </div>
                        </div>
                    </motion.div>
                )}

                {/* ============ TAB 4: HISTORY ============ */}
                {tab === 'history' && (
                    <motion.div key="history" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                        <div className="glass-card">
                            <div className="card-title"><span className="icon">📋</span>{t('nav_history')}</div>
                            {history.length === 0 ? (
                                <div className="empty-state"><div className="empty-icon">📋</div>{t('history_empty')}</div>
                            ) : (
                                <div style={{ overflowX: 'auto' }}>
                                    <table className="history-table">
                                        <thead><tr><th>{t('col_date')}</th><th>{t('col_patient')}</th><th>{t('age', 'Age')}</th><th>{t('q_gender', 'Gender')}</th><th>{t('col_risk')}</th><th>{t('col_tier')}</th><th>{t('col_action')}</th></tr></thead>
                                        <tbody>
                                            {history.map(r => (
                                                <tr key={r.id}>
                                                    <td>{r.created_at}</td>
                                                    <td>{r.patient_name}</td>
                                                    <td>{r.age}</td>
                                                    <td>{t(`gender_${(r.gender || '').toLowerCase()}`, r.gender)}</td>
                                                    <td>{(r.risk_score * 100).toFixed(1)}%</td>
                                                    <td><span className={`risk-tier ${tierClass(r.risk_tier)}`}>{t(`tier_${tierClass(r.risk_tier).replace('-', '_')}`, r.risk_tier)}</span></td>
                                                    <td><button className="btn-delete" onClick={() => deleteHistory(r.id)}>✕</button></td>
                                                </tr>
                                            ))}
                                        </tbody>
                                    </table>
                                </div>
                            )}
                        </div>
                    </motion.div>
                )}
            </AnimatePresence>
        </div>
    );
}
