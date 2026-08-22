/**
 * Coda Matrix Visual AI — ChatGPT-Style Chat Frontend
 *
 * Features:
 * - Chat conversation with POST /infer endpoint
 * - localStorage-based chat history
 * - Sidebar with "Nuevo Chat" and history list
 * - Collapsible sidebar
 * - Suggestion prompts on welcome screen
 */

// ═══ Configuration ══════════════════════════════════════════════
const CONFIG = {
    INFER_ENDPOINT: '/infer',
    KNOWLEDGE_DIR: '.coda',
    HISTORY_KEY: 'coda_matrix_chat_history',
    CURRENT_CHAT_KEY: 'coda_matrix_current_chat',
    MAX_HISTORY_ITEMS: 50,
};

// ═══ State ══════════════════════════════════════════════════════
let currentMessages = [];
let currentChatId = null;
let isProcessing = false;

// ═══ DOM References ═════════════════════════════════════════════
const sidebar = document.getElementById('sidebar');
const toggleSidebarBtn = document.getElementById('toggle-sidebar-btn');
const newChatBtn = document.getElementById('new-chat-btn');
const historyList = document.getElementById('history-list');
const chatArea = document.getElementById('chat-area');
const welcomeScreen = document.getElementById('welcome-screen');
const promptInput = document.getElementById('prompt-input');
const sendBtn = document.getElementById('send-btn');

// ═══ Initialize ═════════════════════════════════════════════════
document.addEventListener('DOMContentLoaded', () => {
    loadHistory();
    restoreCurrentChat();
    promptInput.focus();
    autoResizeInput();
});

// ═══ Sidebar Toggle ═════════════════════════════════════════════
toggleSidebarBtn.addEventListener('click', () => {
    sidebar.classList.toggle('collapsed');
});

// ═══ New Chat ═══════════════════════════════════════════════════
newChatBtn.addEventListener('click', () => {
    startNewChat();
});

function startNewChat() {
    // Save current chat before starting new one
    if (currentMessages.length > 0) {
        saveChatToHistory();
    }

    currentMessages = [];
    currentChatId = null;
    localStorage.removeItem(CONFIG.CURRENT_CHAT_KEY);

    // Clear chat area and show welcome
    clearChatArea();
    showWelcomeScreen();
    promptInput.focus();
}

// ═══ Suggestion Buttons ═════════════════════════════════════════
document.addEventListener('click', (e) => {
    if (e.target.classList.contains('suggestion-btn')) {
        const prompt = e.target.getAttribute('data-prompt');
        if (prompt) {
            promptInput.value = prompt;
            handleSend();
        }
    }
});

// ═══ Input Handling ═════════════════════════════════════════════
promptInput.addEventListener('input', () => {
    autoResizeInput();
    sendBtn.disabled = promptInput.value.trim().length === 0;
});

promptInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        if (!sendBtn.disabled) {
            handleSend();
        }
    }
});

sendBtn.addEventListener('click', handleSend);

function autoResizeInput() {
    promptInput.style.height = 'auto';
    const newHeight = Math.min(promptInput.scrollHeight, 200);
    promptInput.style.height = newHeight + 'px';
}

// ═══ Send Message ═══════════════════════════════════════════════
async function handleSend() {
    const prompt = promptInput.value.trim();
    if (!prompt || isProcessing) return;

    // Clear input
    promptInput.value = '';
    promptInput.style.height = 'auto';
    sendBtn.disabled = true;

    // Hide welcome screen
    hideWelcomeScreen();

    // Add user message
    addMessage('user', prompt);
    currentMessages.push({ role: 'user', content: prompt });

    // Show typing indicator
    const typingEl = addTypingIndicator();
    isProcessing = true;

    try {
        // Call /infer endpoint
        const response = await fetch(CONFIG.INFER_ENDPOINT, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                prompt: prompt,
                knowledge_dir: CONFIG.KNOWLEDGE_DIR
            })
        });

        // Remove typing indicator
        removeTypingIndicator(typingEl);

        if (response.ok) {
            const text = await response.text();
            const aiContent = text || 'Procesando interferencia óptica. Mi base de conocimiento actual no contiene la respuesta exacta a este prompt. Destilando nuevos modelos expandirá mi inteligencia.';
            addMessage('ai', aiContent);
            currentMessages.push({ role: 'ai', content: aiContent });
        } else {
            const fallback = 'Procesando interferencia óptica. Mi base de conocimiento actual no contiene la respuesta exacta a este prompt. Destilando nuevos modelos expandirá mi inteligencia.';
            addMessage('ai', fallback);
            currentMessages.push({ role: 'ai', content: fallback });
        }

    } catch (err) {
        removeTypingIndicator(typingEl);
        const offline = 'Procesando interferencia óptica. Mi base de conocimiento actual no contiene la respuesta exacta a este prompt. Destilando nuevos modelos expandirá mi inteligencia.';
        addMessage('ai', offline);
        currentMessages.push({ role: 'ai', content: offline });
    } finally {
        isProcessing = false;
        // Auto-save chat
        saveChatToHistory();
        loadHistory();
        promptInput.focus();
    }
}

// ═══ Message Rendering ══════════════════════════════════════════
function addMessage(role, content) {
    // Ensure messages container exists
    let container = chatArea.querySelector('.messages-container');
    if (!container) {
        container = document.createElement('div');
        container.className = 'messages-container';
        chatArea.appendChild(container);
    }

    const msg = document.createElement('div');
    msg.className = `message ${role === 'user' ? 'user-message' : 'ai-message'}`;

    const avatar = document.createElement('div');
    avatar.className = 'message-avatar';
    avatar.textContent = role === 'user' ? 'U' : '⬡';

    const bubble = document.createElement('div');
    bubble.className = 'message-bubble';
    bubble.textContent = content;

    msg.appendChild(avatar);
    msg.appendChild(bubble);
    container.appendChild(msg);
    scrollToBottom();
}

function addTypingIndicator() {
    let container = chatArea.querySelector('.messages-container');
    if (!container) {
        container = document.createElement('div');
        container.className = 'messages-container';
        chatArea.appendChild(container);
    }

    const msg = document.createElement('div');
    msg.className = 'message ai-message';
    msg.id = 'typing-msg';

    const avatar = document.createElement('div');
    avatar.className = 'message-avatar';
    avatar.textContent = '⬡';

    const bubble = document.createElement('div');
    bubble.className = 'message-bubble';
    bubble.innerHTML = '<div class="typing-indicator"><span></span><span></span><span></span></div>';

    msg.appendChild(avatar);
    msg.appendChild(bubble);
    container.appendChild(msg);
    scrollToBottom();
    return msg;
}

function removeTypingIndicator(el) {
    if (el && el.parentNode) {
        el.remove();
    }
}

function scrollToBottom() {
    chatArea.scrollTop = chatArea.scrollHeight;
}

// ═══ Welcome Screen ═════════════════════════════════════════════
function showWelcomeScreen() {
    if (!chatArea.querySelector('#welcome-screen')) {
        // Re-create welcome screen
        const ws = document.createElement('div');
        ws.id = 'welcome-screen';
        ws.className = 'welcome-screen';
        ws.innerHTML = `
            <div class="welcome-icon">&#x2B21;</div>
            <h1 class="welcome-title">Coda Matrix Visual AI</h1>
            <p class="welcome-subtitle">Motor AGI Holográfico &mdash; Inferencia Óptica Fourier</p>
            <div class="welcome-suggestions">
                <button class="suggestion-btn" data-prompt="Analiza la coherencia espectral de este tensor">Analizar coherencia espectral</button>
                <button class="suggestion-btn" data-prompt="Visualiza el campo tensorial 3D">Visualizar campo tensorial</button>
                <button class="suggestion-btn" data-prompt="Explica el motor de inferencia holográfica">Explicar inferencia holográfica</button>
                <button class="suggestion-btn" data-prompt="Ejecuta una destilación FFT sobre la base de conocimiento">Destilación FFT</button>
            </div>
        `;
        chatArea.appendChild(ws);
    }
}

function hideWelcomeScreen() {
    const ws = chatArea.querySelector('#welcome-screen');
    if (ws) ws.remove();
}

function clearChatArea() {
    chatArea.innerHTML = '';
}

// ═══ Chat History (localStorage) ════════════════════════════════
function getHistory() {
    try {
        const data = localStorage.getItem(CONFIG.HISTORY_KEY);
        return data ? JSON.parse(data) : [];
    } catch {
        return [];
    }
}

function saveChatToHistory() {
    if (currentMessages.length === 0) return;

    const history = getHistory();

    // Generate title from first user message
    const firstUserMsg = currentMessages.find(m => m.role === 'user');
    const title = firstUserMsg
        ? firstUserMsg.content.substring(0, 60) + (firstUserMsg.content.length > 60 ? '...' : '')
        : 'Nuevo Chat';

    // Generate chat ID if new
    if (!currentChatId) {
        currentChatId = 'chat_' + Date.now() + '_' + Math.random().toString(36).substring(2, 8);
    }

    // Find existing or create new entry
    const existingIdx = history.findIndex(h => h.id === currentChatId);
    const entry = {
        id: currentChatId,
        title: title,
        messages: [...currentMessages],
        updatedAt: Date.now()
    };

    if (existingIdx >= 0) {
        history[existingIdx] = entry;
    } else {
        history.unshift(entry);
    }

    // Trim to max items
    if (history.length > CONFIG.MAX_HISTORY_ITEMS) {
        history.length = CONFIG.MAX_HISTORY_ITEMS;
    }

    localStorage.setItem(CONFIG.HISTORY_KEY, JSON.stringify(history));

    // Save current chat ID
    localStorage.setItem(CONFIG.CURRENT_CHAT_KEY, currentChatId);
}

function loadHistory() {
    const history = getHistory();
    historyList.innerHTML = '';

    history.forEach(entry => {
        const item = document.createElement('div');
        item.className = 'history-item' + (entry.id === currentChatId ? ' active' : '');
        item.setAttribute('data-chat-id', entry.id);

        const titleSpan = document.createElement('span');
        titleSpan.className = 'history-item-title';
        titleSpan.textContent = entry.title;

        const deleteBtn = document.createElement('button');
        deleteBtn.className = 'history-item-delete';
        deleteBtn.textContent = '✕';
        deleteBtn.setAttribute('data-delete-id', entry.id);

        item.appendChild(titleSpan);
        item.appendChild(deleteBtn);
        historyList.appendChild(item);
    });

    // Event delegation for history items
    historyList.onclick = (e) => {
        const deleteBtn = e.target.closest('.history-item-delete');
        if (deleteBtn) {
            e.stopPropagation();
            const deleteId = deleteBtn.getAttribute('data-delete-id');
            deleteChatFromHistory(deleteId);
            return;
        }

        const historyItem = e.target.closest('.history-item');
        if (historyItem) {
            const chatId = historyItem.getAttribute('data-chat-id');
            loadChat(chatId);
        }
    };
}

function deleteChatFromHistory(chatId) {
    let history = getHistory();
    history = history.filter(h => h.id !== chatId);
    localStorage.setItem(CONFIG.HISTORY_KEY, JSON.stringify(history));

    // If we deleted the current chat, start new
    if (chatId === currentChatId) {
        startNewChat();
    }

    loadHistory();
}

function loadChat(chatId) {
    // Save current first
    if (currentMessages.length > 0 && currentChatId !== chatId) {
        saveChatToHistory();
    }

    const history = getHistory();
    const entry = history.find(h => h.id === chatId);
    if (!entry) return;

    currentChatId = entry.id;
    currentMessages = [...entry.messages];
    localStorage.setItem(CONFIG.CURRENT_CHAT_KEY, currentChatId);

    // Render messages
    clearChatArea();
    hideWelcomeScreen();

    let container = document.createElement('div');
    container.className = 'messages-container';
    chatArea.appendChild(container);

    currentMessages.forEach(msg => {
        const msgEl = document.createElement('div');
        msgEl.className = `message ${msg.role === 'user' ? 'user-message' : 'ai-message'}`;

        const avatar = document.createElement('div');
        avatar.className = 'message-avatar';
        avatar.textContent = msg.role === 'user' ? 'U' : '⬡';

        const bubble = document.createElement('div');
        bubble.className = 'message-bubble';
        bubble.textContent = msg.content;

        msgEl.appendChild(avatar);
        msgEl.appendChild(bubble);
        container.appendChild(msgEl);
    });

    scrollToBottom();
    loadHistory();
    promptInput.focus();
}

function restoreCurrentChat() {
    const savedId = localStorage.getItem(CONFIG.CURRENT_CHAT_KEY);
    if (savedId) {
        const history = getHistory();
        const entry = history.find(h => h.id === savedId);
        if (entry && entry.messages.length > 0) {
            loadChat(savedId);
            return;
        }
    }
    showWelcomeScreen();
}
