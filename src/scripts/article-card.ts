export function showArticleCard(card: HTMLElement, title: string, summary?: string, tint?: string) {
  const heading = document.createElement('strong');
  heading.textContent = title;
  if (tint) heading.style.setProperty('--tint', tint);
  card.replaceChildren(heading);

  if (summary) {
    const caption = document.createElement('span');
    caption.textContent = summary;
    card.append(caption);
  }
  card.hidden = false;
}
