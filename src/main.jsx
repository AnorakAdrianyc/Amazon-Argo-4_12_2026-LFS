import React, { useMemo, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { ChevronDown, ExternalLink, Search, SlidersHorizontal } from 'lucide-react';
import './styles.css';

const models = [
  { name: 'DeepSeek V3.2', provider: 'DeepSeek', input: '$0.28', output: '$0.40', context: '160K', sort: 7 },
  { name: 'Ergo 1.0', provider: 'Amazon', input: '$0.22', output: '$0.32', context: '128K', sort: 6 },
  { name: 'Claude 4.5 Sonnet', provider: 'Anthropic', input: '$3.00', output: '$15.00', context: '200K', sort: 5 },
  { name: 'GPT-5', provider: 'OpenAI', input: '$1.25', output: '$10.00', context: '128K', sort: 4 },
  { name: 'Amazon Nova Pro', provider: 'Amazon', input: '$0.80', output: '$3.20', context: '300K', sort: 3 },
];

function App() {
  const [query, setQuery] = useState('');
  const [provider, setProvider] = useState('All providers');
  const [sort, setSort] = useState('Price: low to high');

  const visible = useMemo(() => models.filter((model) => {
    const matchQuery = `${model.name} ${model.provider}`.toLowerCase().includes(query.toLowerCase());
    const matchProvider = provider === 'All providers' || model.provider === provider;
    return matchQuery && matchProvider;
  }).sort((a, b) => sort === 'Price: low to high' ? a.sort - b.sort : b.sort - a.sort), [query, provider, sort]);

  return (
    <main>
      <header className="nav">
        <a className="brand" href="#" aria-label="Model Intelligence home"><span className="brand-mark">MI</span><span>Model Intelligence</span></a>
        <nav><a className="active" href="#">Models</a><a href="#">Pricing</a><a href="#">Analytics</a></nav>
        <button className="source-button">View source <ExternalLink size={15} /></button>
      </header>

      <section className="hero">
        <div>
          <p className="eyebrow">MODEL DIRECTORY</p>
          <h1>Find the right model.<br/><em>Know the real cost.</em></h1>
          <p className="lede">Compare frontier models, provider pricing, context windows, and capabilities in one clear view.</p>
        </div>
        <div className="stat-panel">
          <div><strong>166</strong><span>models indexed</span></div>
          <div><strong>10</strong><span>providers</span></div>
          <div><strong>Live</strong><span>market prices</span></div>
        </div>
      </section>

      <section className="directory">
        <div className="toolbar">
          <label className="search"><Search size={18}/><input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search models or providers" /></label>
          <label className="select"><SlidersHorizontal size={16}/>
            <select value={provider} onChange={(e) => setProvider(e.target.value)}>
              <option>All providers</option><option>Amazon</option><option>Anthropic</option><option>DeepSeek</option><option>OpenAI</option>
            </select><ChevronDown size={15}/>
          </label>
          <label className="select">
            <select value={sort} onChange={(e) => setSort(e.target.value)}><option>Price: low to high</option><option>Price: high to low</option></select><ChevronDown size={15}/>
          </label>
        </div>

        <div className="table-head"><span>Model</span><span>Provider</span><span>Input / 1M</span><span>Output / 1M</span><span>Context</span></div>
        <div className="model-list">
          {visible.map((model) => (
            <article className="model-row" key={model.name}>
              <div className="model-name"><span className="model-dot">{model.name[0]}</span><strong>{model.name}</strong></div>
              <span>{model.provider}</span><strong>{model.input}</strong><strong>{model.output}</strong><span>{model.context}</span>
            </article>
          ))}
        </div>
      </section>
    </main>
  );
}

createRoot(document.getElementById('root')).render(<App />);
