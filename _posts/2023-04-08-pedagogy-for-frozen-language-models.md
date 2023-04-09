---
layout: post
title: "Pedagogy for Frozen Language Models"
date: 2023-04-08
---

<style>
.chat-bubble {
  max-width: 600px;
  background-color: #ffffff;
  border-radius: 10px;
  padding: 30px 20px 20px 40px;
  box-shadow: 0 2px 6px rgba(0, 0, 0, 0.1);
  position: relative;
  display: inline-block;
}

.chat-bubble-single {
  width: 100%;
}

.chat-bubble-double {
  width: calc(50% - 20px);
  box-sizing: border-box;
  display: inline-block;
  vertical-align: top;
}


.highlight {
  background-color: #ffeb3b;
  font-weight: bold;
}

.title-bubble {
  background-color: #1e88e5;
  padding: 5px 15px;
  border-radius: 5px;
  position: absolute;
  top: -10px;
  left: 50%;
  transform: translateX(-50%);
  z-index: 1;
}

.annotation-line {
  position: absolute;
  width: 2px;
  left: 0;
  top: 50%;
  height: 100%;
}

.annotation-text {
  position: absolute;
  left: -20px;
  top: 50%;
  transform: translateY(-50%);
  white-space: nowrap;
}

.chat-bubble-container {
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  margin-bottom: 20px;
}
</style>


<div class="chat-bubble">
  <div class="title-bubble" id="title-bubble">Title</div>
  <div class="annotation-line" id="annotation-line"></div>
  <div class="annotation-text" id="annotation-text">Testing annotation</div>
    <div class="chat-bubble">
      <p class="text">I'd like to <span class="highlight">generate visualizations</span> for a blog post I'm writing about language models. The text will be in dialogue format and should allow for annotation and highlighting.</p>
    </div>
</div>

<div class="chat-bubble-container">
  <div class="chat-bubble chat-bubble-double">
  <div class="title-bubble" id="title-bubble">Title</div>
  <div class="annotation-line" id="annotation-line"></div>
  <div class="annotation-text" id="annotation-text">Testing annotation</div>
    <div class="chat-bubble">
      <p class="text">I'd like to <span class="highlight">generate visualizations</span> for a blog post I'm writing about language models. The text will be in dialogue format and should allow for annotation and highlighting.</p>
    </div>
  </div>
  <div class="chat-bubble chat-bubble-double">
  <div class="title-bubble" id="title-bubble">Title</div>
  <div class="annotation-line" id="annotation-line"></div>
  <div class="annotation-text" id="annotation-text">Testing annotation</div>
    <div class="chat-bubble">
      <p class="text">I'd like to <span class="highlight">generate visualizations</span> for a blog post I'm writing about language models. The text will be in dialogue format and should allow for annotation and highlighting.</p>
    </div>
  </div>
</div>


<script>
function getRandomColor() {
    const hue = Math.floor(Math.random() * 360);
    const saturation = 100;
    const lightness = 80;
    return `hsl(${hue}, ${saturation}%, ${lightness}%)`;
}

document.addEventListener("DOMContentLoaded", function() {
  const chatBubbles = document.querySelectorAll(".chat-bubble");

  chatBubbles.forEach(chatBubble => {
    const randomColor = getRandomColor();

    const titleBubble = chatBubble.querySelector(".title-bubble");
    titleBubble.style.backgroundColor = randomColor;

    const highlightedElements = chatBubble.querySelectorAll(".highlight");
    highlightedElements.forEach(element => {
      element.style.backgroundColor = randomColor;
    });

    const annotationLine = chatBubble.querySelector(".annotation-line");
    annotationLine.style.backgroundColor = randomColor;

    const annotationText = chatBubble.querySelector(".annotation-text");
    annotationText.style.color = randomColor;

    const annotatedElement = chatBubble.querySelector(".annotate");
    annotatedElement.addEventListener("mouseenter", () => {
      const annotationTextContent = annotatedElement.getAttribute("data-annotation");
      annotationText.innerHTML = annotationTextContent;
    });

    annotatedElement.addEventListener("mouseleave", () => {
      annotationText.innerHTML = "";
    });
  });
});


</script>

