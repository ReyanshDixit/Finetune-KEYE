import { createRoot } from 'react-dom/client';
import { App } from './App';
import './styles.css';
const target = document.getElementById('root');
if (!target) throw new Error('Missing application root');
createRoot(target).render(<App />);
