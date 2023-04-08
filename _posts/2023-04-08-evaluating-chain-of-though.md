---
layout: post
title: "Exploring Failures in Chain-of-Thought Prompting and Their Lessons"
date: 2023-04-08
---

<style>
.chat-bubble {
  max-width: 600px;
  background-color: #ffffff;
  border-radius: 10px;
  padding: 20px;
  box-shadow: 0 2px 6px rgba(0, 0, 0, 0.1);
  position: relative;
}

.highlight {
  background-color: #ffeb3b;
  font-weight: bold;
}

.annotate {
  text-decoration: underline;
  cursor: pointer;
  color: #1e88e5;
}

.annotation-box {
  display: none;
  background-color: #ffffff;
  border: 1px solid #cccccc;
  border-radius: 5px;
  padding: 10px;
  position: absolute;
  width: 250px;
  top: 100%;
  left: 50%;
  transform: translateX(-50%);
  margin-top: 15px;
  box-shadow: 0 2px 6px rgba(0, 0, 0, 0.1);
}

.title-bubble {
  background-color: #1e88e5;
  color: #ffffff;
  padding: 5px 15px;
  border-radius: 5px;
  position: absolute;
  top: -10px;
  left: 50%;
  transform: translateX(-50%);
  z-index: 1;
}
</style>


<div class="chat-bubble">
  <div class="title-bubble" id="title-bubble">Title</div>
    <div class="chat-bubble">
      <p class="text">I'd like to <span class="highlight">generate visualizations</span> for a blog post I'm writing about <span class="annotate" data-annotation="Language models are AI algorithms that can understand and generate human-like text.">language models</span>. The text will be in dialogue format and should allow for annotation and highlighting.</p>
      <div class="annotation-box" id="annotation-box"></div>
    </div>
</div>

<script>
function getRandomColor() {
    const hue = Math.floor(Math.random() * 360);
    const saturation = 100;
    const lightness = 50;
    return `hsl(${hue}, ${saturation}%, ${lightness}%)`;
}

document.addEventListener("DOMContentLoaded", function() {
  const annotatedElement = document.querySelector(".annotate");
  const annotationBox = document.getElementById("annotation-box");
  const titleBubble = document.getElementById("title-bubble");
  const highlightedElements = document.querySelectorAll(".highlight");

  const randomColor = getRandomColor();
  titleBubble.style.backgroundColor = randomColor;
  highlightedElements.forEach(element => {
    element.style.backgroundColor = randomColor;
  });

  annotatedElement.addEventListener("mouseenter", () => {
    const annotationText = annotatedElement.getAttribute("data-annotation");
    annotationBox.innerHTML = annotationText;
    annotationBox.style.display = "block";
  });

  annotatedElement.addEventListener("mouseleave", () => {
    annotationBox.style.display = "none";
  });
});
</script>

