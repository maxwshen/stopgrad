const slider = document.querySelector('#tau');
const output = document.querySelector('#tau-output');
function updateHandoff() {
  const tau = Number(slider.value);
  const initial = 100 * Math.exp(-tau);
  output.textContent = tau.toFixed(1);
  document.querySelector('#euler-true').style.width = `${100 - initial}%`;
  document.querySelector('#euler-initial').style.width = `${initial}%`;
  document.querySelector('#lag-initial').style.width = `${initial}%`;
  document.querySelector('#lag-true').style.width = `${100 - initial}%`;
}
slider.addEventListener('input', updateHandoff);
updateHandoff();
document.querySelector('#copy-bib').addEventListener('click', async event => {
  try {
    await navigator.clipboard.writeText(document.querySelector('#bibtex').textContent);
    event.currentTarget.textContent = 'Copied';
    setTimeout(() => { event.currentTarget.textContent = 'Copy citation'; }, 2000);
  } catch (_) {
    event.currentTarget.textContent = 'Select citation below to copy';
  }
});
