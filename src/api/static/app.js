const form =
    document.getElementById("chat-form");

const input =
    document.getElementById("message-input");

const chat =
    document.getElementById("chat");

const sendButton =
    document.getElementById("send-button");


function addMessage(role, text) {

    const message =
        document.createElement("div");

    message.className =
        `message ${role}`;

    const bubble =
        document.createElement("div");

    bubble.className = "bubble";

    bubble.textContent = text;

    message.appendChild(bubble);

    chat.appendChild(message);

    chat.scrollTop =
        chat.scrollHeight;

    return bubble;
}


function addAssistantMessage(
    text,
    sources
) {

    const message =
        document.createElement("div");

    message.className =
        "message assistant";

    const bubble =
        document.createElement("div");

    bubble.className = "bubble";

    const answer =
        document.createElement("div");

    answer.textContent = text;

    bubble.appendChild(answer);


    if (sources && sources.length > 0) {

        const sourceContainer =
            document.createElement("div");

        sourceContainer.className =
            "sources";


        const title =
            document.createElement("div");

        title.className =
            "sources-title";

        title.textContent =
            "Supporting reviews";

        sourceContainer.appendChild(
            title
        );


        sources.forEach(source => {

            const item =
                document.createElement("span");

            item.className =
                "source";

            item.textContent =
                `${source.review_id} · `
                + `${source.similarity_score.toFixed(3)}`;

            sourceContainer.appendChild(
                item
            );

        });


        bubble.appendChild(
            sourceContainer
        );
    }


    message.appendChild(bubble);

    chat.appendChild(message);

    chat.scrollTop =
        chat.scrollHeight;
}


async function sendMessage(message) {

    addMessage(
        "user",
        message
    );


    const loadingBubble =
        addMessage(
            "assistant",
            "Analyzing customer feedback..."
        );

    loadingBubble.classList.add(
        "loading"
    );


    sendButton.disabled = true;


    try {

        const response =
            await fetch(
                "/chat",
                {
                    method: "POST",

                    headers: {
                        "Content-Type":
                            "application/json"
                    },

                    body: JSON.stringify({
                        message: message
                    })
                }
            );


        if (!response.ok) {
            throw new Error(
                "Request failed"
            );
        }


        const data =
            await response.json();


        loadingBubble.parentElement.remove();


        addAssistantMessage(
            data.answer,
            data.sources
        );


    } catch (error) {

        loadingBubble.textContent =
            "Something went wrong. "
            + "Please try again.";

    } finally {

        sendButton.disabled = false;

        input.focus();

    }
}


form.addEventListener(
    "submit",
    async event => {

        event.preventDefault();

        const message =
            input.value.trim();

        if (!message) {
            return;
        }

        input.value = "";

        await sendMessage(
            message
        );
    }
);


function useSuggestion(button) {

    const message =
        button.textContent
            .replace(/\s+/g, " ")
            .trim();

    sendMessage(message);
}