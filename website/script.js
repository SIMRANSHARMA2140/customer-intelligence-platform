// Smoothly close the gap between the fixed navigation
// and anchored sections.

document
    .querySelectorAll(
        'a[href^="#"]'
    )
    .forEach(link => {

        link.addEventListener(
            "click",
            event => {

                const targetId =
                    link.getAttribute(
                        "href"
                    );

                if (
                    !targetId
                    || targetId === "#"
                ) {
                    return;
                }

                const target =
                    document.querySelector(
                        targetId
                    );

                if (!target) {
                    return;
                }

                event.preventDefault();

                target.scrollIntoView({
                    behavior: "smooth",
                    block: "start"
                });
            }
        );
    });


// Highlight navigation section while scrolling.

const sections =
    document.querySelectorAll(
        "section[id], header[id]"
    );

const navLinks =
    document.querySelectorAll(
        '.nav-links a[href^="#"]'
    );


const observer =
    new IntersectionObserver(

        entries => {

            entries.forEach(
                entry => {

                    if (
                        !entry.isIntersecting
                    ) {
                        return;
                    }

                    navLinks.forEach(
                        link => {

                            link.classList.remove(
                                "active"
                            );

                            if (
                                link.getAttribute(
                                    "href"
                                )
                                ===
                                `#${entry.target.id}`
                            ) {

                                link.classList.add(
                                    "active"
                                );
                            }
                        }
                    );
                }
            );
        },

        {
            rootMargin:
                "-35% 0px -55% 0px"
        }
    );


sections.forEach(
    section => {

        observer.observe(
            section
        );
    }
);