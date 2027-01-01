// ==================================================
// Configuration
// ==================================================

const API_BASE_URL =
    "https://customer-intelligence-api-474437672387.us-west1.run.app";


// ==================================================
// Session
// ==================================================

let sessionId =
    sessionStorage.getItem(
        "ci_session_id"
    );


if (!sessionId) {

    sessionId =
        crypto.randomUUID();

    sessionStorage.setItem(
        "ci_session_id",
        sessionId
    );
}


// ==================================================
// Elements
// ==================================================

const form =
    document.getElementById(
        "chat-form"
    );

const input =
    document.getElementById(
        "chat-input"
    );

const sendButton =
    document.getElementById(
        "send-button"
    );

const messages =
    document.getElementById(
        "messages"
    );

const starterPrompts =
    document.getElementById(
        "starter-prompts"
    );

const status =
    document.getElementById(
        "system-status"
    );

const statusText =
    document.getElementById(
        "status-text"
    );


// ==================================================
// HTML safety + formatting
// ==================================================

function escapeHtml(text) {

    return String(text)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
}


function formatInline(text) {

    let safe =
        escapeHtml(text);


    safe = safe.replace(
        /\*\*(.+?)\*\*/g,
        "<strong>$1</strong>"
    );


    safe = safe.replace(
        /`([^`]+)`/g,
        "<code>$1</code>"
    );


    return safe;
}


function renderMarkdown(text) {

    const lines =
        String(text)
            .replace(/\r/g, "")
            .split("\n");


    let html = "";

    let listType = null;


    function closeList() {

        if (listType) {

            html +=
                `</${listType}>`;

            listType = null;
        }
    }


    const headings = [
        "PRIORITY",
        "ISSUE",
        "TREND SIGNAL",
        "CUSTOMER EVIDENCE",
        "RECOMMENDED ACTIONS",
        "SUPPORTING REVIEWS",
    ];


    for (const rawLine of lines) {

        const line =
            rawLine.trim();


        if (!line) {

            closeList();

            continue;
        }


        if (
            line.startsWith("### ")
            || line.startsWith("## ")
            || line.startsWith("# ")
        ) {

            closeList();

            const heading =
                line.replace(
                    /^#{1,3}\s+/,
                    ""
                );


            html +=
                `<h3>${
                    formatInline(
                        heading
                    )
                }</h3>`;

            continue;
        }


        if (
            headings.includes(
                line
            )
        ) {

            closeList();

            html +=
                `<h3>${
                    escapeHtml(line)
                }</h3>`;

            continue;
        }


        if (
            /^[-*]\s+/.test(line)
        ) {

            if (
                listType !== "ul"
            ) {

                closeList();

                html += "<ul>";

                listType = "ul";
            }


            html +=
                `<li>${
                    formatInline(
                        line.replace(
                            /^[-*]\s+/,
                            ""
                        )
                    )
                }</li>`;

            continue;
        }


        if (
            /^\d+\.\s+/.test(line)
        ) {

            if (
                listType !== "ol"
            ) {

                closeList();

                html += "<ol>";

                listType = "ol";
            }


            html +=
                `<li>${
                    formatInline(
                        line.replace(
                            /^\d+\.\s+/,
                            ""
                        )
                    )
                }</li>`;

            continue;
        }


        closeList();


        html +=
            `<p>${
                formatInline(line)
            }</p>`;
    }


    closeList();


    return html;
}


// ==================================================
// Backend status
// ==================================================

async function checkBackend() {

    try {

        const response =
            await fetch(
                `${API_BASE_URL}/health`
            );


        if (!response.ok) {

            throw new Error(
                "Health check failed"
            );
        }


        status.classList.remove(
            "offline"
        );

        status.classList.add(
            "online"
        );

        statusText.textContent =
            "System Ready";


        sendButton.disabled =
            false;


    } catch (error) {

        console.error(
            "Backend unavailable:",
            error
        );


        status.classList.remove(
            "online"
        );

        status.classList.add(
            "offline"
        );

        statusText.textContent =
            "Assistant Offline";


        sendButton.disabled =
            true;
    }
}


// ==================================================
// Messages
// ==================================================

function scrollToBottom() {

    messages.scrollTop =
        messages.scrollHeight;
}


function addUserMessage(text) {

    const wrapper =
        document.createElement(
            "div"
        );

    wrapper.className =
        "message user";


    const content =
        document.createElement(
            "div"
        );

    content.className =
        "message-content";


    const bubble =
        document.createElement(
            "div"
        );

    bubble.className =
        "bubble";

    bubble.textContent =
        text;


    content.appendChild(
        bubble
    );

    wrapper.appendChild(
        content
    );

    messages.appendChild(
        wrapper
    );


    scrollToBottom();
}


function addAssistantMessage(
    answer,
    sources = []
) {

    const wrapper =
        document.createElement(
            "div"
        );

    wrapper.className =
        "message assistant";


    const avatar =
        document.createElement(
            "div"
        );

    avatar.className =
        "avatar";

    avatar.textContent =
        "AI";


    const content =
        document.createElement(
            "div"
        );

    content.className =
        "message-content";


    const label =
        document.createElement(
            "div"
        );

    label.className =
        "message-label";

    label.textContent =
        "Customer Intelligence Assistant";


    const bubble =
        document.createElement(
            "div"
        );

    bubble.className =
        "bubble";


    bubble.innerHTML =
        renderMarkdown(
            answer
        );


    if (
        Array.isArray(sources)
        && sources.length > 0
    ) {

        const sourcesBox =
            document.createElement(
                "div"
            );

        sourcesBox.className =
            "sources";


        const sourcesTitle =
            document.createElement(
                "div"
            );

        sourcesTitle.className =
            "sources-title";

        sourcesTitle.textContent =
            "Supporting reviews";


        const sourceList =
            document.createElement(
                "div"
            );

        sourceList.className =
            "source-list";


        sources.forEach(
            source => {

                const item =
                    document.createElement(
                        "span"
                    );

                item.className =
                    "source";


                const score =
                    Number(
                        source.similarity_score
                    );


                item.textContent =
                    `${source.review_id}`
                    +
                    (
                        Number.isFinite(score)
                        ? ` · ${score.toFixed(3)}`
                        : ""
                    );


                sourceList.appendChild(
                    item
                );
            }
        );


        sourcesBox.appendChild(
            sourcesTitle
        );

        sourcesBox.appendChild(
            sourceList
        );

        bubble.appendChild(
            sourcesBox
        );
    }


    content.appendChild(
        label
    );

    content.appendChild(
        bubble
    );


    wrapper.appendChild(
        avatar
    );

    wrapper.appendChild(
        content
    );


    messages.appendChild(
        wrapper
    );


    scrollToBottom();
}


function addLoadingMessage() {

    const wrapper =
        document.createElement(
            "div"
        );

    wrapper.className =
        "message assistant";


    const avatar =
        document.createElement(
            "div"
        );

    avatar.className =
        "avatar";

    avatar.textContent =
        "AI";


    const content =
        document.createElement(
            "div"
        );

    content.className =
        "message-content";


    const bubble =
        document.createElement(
            "div"
        );

    bubble.className =
        "bubble";


    bubble.innerHTML = `
        <div class="loading-dots">
            <span></span>
            <span></span>
            <span></span>
        </div>
    `;


    content.appendChild(
        bubble
    );

    wrapper.appendChild(
        avatar
    );

    wrapper.appendChild(
        content
    );


    messages.appendChild(
        wrapper
    );


    scrollToBottom();


    return wrapper;
}


// ==================================================
// API
// ==================================================

async function sendMessage(message) {

    if (!message) {
        return;
    }


    if (starterPrompts) {

        starterPrompts.style.display =
            "none";
    }


    addUserMessage(
        message
    );


    const loading =
        addLoadingMessage();


    sendButton.disabled =
        true;

    input.disabled =
        true;


    try {

        const response =
            await fetch(
                `${API_BASE_URL}/chat`,
                {
                    method:
                        "POST",

                    headers: {
                        "Content-Type":
                            "application/json"
                    },

                    body:
                        JSON.stringify(
                            {
                                message:
                                    message,

                                session_id:
                                    sessionId
                            }
                        )
                }
            );


        if (!response.ok) {

            throw new Error(
                `HTTP ${
                    response.status
                }`
            );
        }


        const data =
            await response.json();


        loading.remove();


        addAssistantMessage(
            data.answer,
            data.sources
        );


    } catch (error) {

        console.error(
            "Chat request failed:",
            error
        );


        loading.remove();


        addAssistantMessage(
            "The Customer Intelligence Assistant "
            + "is temporarily unavailable. "
            + "Please try again shortly."
        );


    } finally {

        input.disabled =
            false;


        sendButton.disabled =
            !status.classList.contains(
                "online"
            );


        input.focus();
    }
}


// ==================================================
// Form
// ==================================================

form.addEventListener(
    "submit",

    event => {

        event.preventDefault();


        const message =
            input.value.trim();


        if (!message) {
            return;
        }


        input.value = "";


        sendMessage(
            message
        );
    }
);


// Enter sends.
// Shift + Enter creates newline.

input.addEventListener(
    "keydown",

    event => {

        if (
            event.key === "Enter"
            && !event.shiftKey
        ) {

            event.preventDefault();

            form.requestSubmit();
        }
    }
);


// ==================================================
// Prompt buttons
// ==================================================

document
    .querySelectorAll(
        ".prompt-button"
    )
    .forEach(
        button => {

            button.addEventListener(
                "click",

                () => {

                    const prompt =
                        button.dataset.prompt;


                    sendMessage(
                        prompt
                    );
                }
            );
        }
    );


// ==================================================
// Start
// ==================================================

sendButton.disabled = true;

checkBackend();