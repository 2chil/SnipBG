/* ============================================================
   SnipBG — cookie consent banner (Google Consent Mode v2)
   ------------------------------------------------------------
   • The inline snippet in every page's <head> sets
     gtag('consent', 'default', ... denied ...) before the GA4
     tag is configured, and restores a saved "granted" choice.
   • This file draws the small bottom banner the first time a
     visitor arrives (no choice stored yet), saves the choice in
     localStorage (key: snipbg_consent) and tells Google Consent
     Mode through gtag('consent', 'update', ...).
   • The footer gets a "Cookie settings" button that reopens the
     banner so the choice can be changed at any time.
   • No external requests and no cookies of our own.
   ============================================================ */
(function () {
  'use strict';

  var STORAGE_KEY = 'snipbg_consent';
  var banner = null;
  var hideTimer = null;

  function readChoice() {
    try {
      var value = window.localStorage.getItem(STORAGE_KEY);
      return (value === 'granted' || value === 'denied') ? value : null;
    } catch (err) {
      return null;
    }
  }

  function storeChoice(value) {
    try { window.localStorage.setItem(STORAGE_KEY, value); } catch (err) { /* private mode */ }
  }

  function updateConsent(value) {
    if (typeof window.gtag !== 'function') return;
    try {
      window.gtag('consent', 'update', {
        analytics_storage: value === 'granted' ? 'granted' : 'denied'
      });
    } catch (err) { /* analytics must never break the page */ }
  }

  function buildBanner() {
    var node = document.createElement('div');
    node.className = 'cookie-banner';
    node.id = 'cookie-banner';
    node.setAttribute('role', 'region');
    node.setAttribute('aria-label', 'Cookie consent');
    node.hidden = true;
    node.innerHTML =
      '<div class="cookie-banner__inner">' +
        '<p class="cookie-banner__text">We use Google Analytics cookies to count visits and see which tools are used. They never receive your images or filenames. ' +
          '<a href="privacy.html#cookies">Privacy policy</a></p>' +
        '<div class="cookie-banner__actions">' +
          '<button type="button" class="btn btn-ghost" data-consent-choice="denied">Decline</button>' +
          '<button type="button" class="btn btn-primary" data-consent-choice="granted">Accept</button>' +
        '</div>' +
      '</div>';
    node.addEventListener('click', function (event) {
      var target = event.target;
      var button = target && target.closest ? target.closest('[data-consent-choice]') : null;
      if (!button) return;
      choose(button.getAttribute('data-consent-choice'));
    });
    return node;
  }

  function showBanner() {
    if (!banner) return;
    if (hideTimer) { clearTimeout(hideTimer); hideTimer = null; }
    banner.hidden = false;
    void banner.offsetHeight; /* let the slide-up transition run */
    banner.classList.add('is-open');
  }

  function hideBanner() {
    if (!banner) return;
    banner.classList.remove('is-open');
    if (hideTimer) clearTimeout(hideTimer);
    hideTimer = setTimeout(function () {
      hideTimer = null;
      if (!banner.classList.contains('is-open')) banner.hidden = true;
    }, 250);
  }

  function choose(value) {
    var hadFocus = banner && banner.contains(document.activeElement);
    storeChoice(value);
    updateConsent(value);
    hideBanner();
    if (hadFocus) {
      var settings = document.querySelector('[data-cookie-settings]');
      if (settings) settings.focus();
    }
  }

  function addCookieSettingsLink() {
    var privacyLink = document.querySelector('.site-footer a[href="privacy.html"]');
    if (!privacyLink || !privacyLink.parentNode) return;
    var item = privacyLink.parentNode;
    var list = item.parentNode;
    if (!list) return;
    if (list.querySelector('[data-cookie-settings]')) return;
    var li = document.createElement('li');
    var button = document.createElement('button');
    button.type = 'button';
    button.className = 'link-btn';
    button.setAttribute('data-cookie-settings', '');
    button.textContent = 'Cookie settings';
    button.addEventListener('click', showBanner);
    li.appendChild(button);
    list.insertBefore(li, item.nextSibling);
  }

  function init() {
    if (document.getElementById('cookie-banner')) return;
    banner = buildBanner();
    document.body.appendChild(banner);
    addCookieSettingsLink();
    if (!readChoice()) showBanner();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
