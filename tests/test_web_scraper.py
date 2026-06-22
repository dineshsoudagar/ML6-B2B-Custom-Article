from __future__ import annotations

import unittest

from app.services.web_scraper import extract_text_from_html, rank_url_for_crawl, resolve_crawlable_url


class WebScraperTests(unittest.TestCase):
    def test_url_filtering_keeps_same_domain_and_rejects_irrelevant_links(self) -> None:
        root_url = "https://example.com"
        current_url = "https://example.com/"

        self.assertEqual(
            resolve_crawlable_url("/about", current_url, root_url),
            "https://example.com/about",
        )
        self.assertEqual(
            resolve_crawlable_url("https://www.example.com/products/", current_url, root_url),
            "https://www.example.com/products",
        )
        self.assertEqual(
            resolve_crawlable_url("/careers/engineering", current_url, root_url),
            "https://example.com/careers/engineering",
        )
        self.assertEqual(
            resolve_crawlable_url("/blog/agentic-ai", current_url, root_url),
            "https://example.com/blog/agentic-ai",
        )
        self.assertEqual(
            resolve_crawlable_url("/contact", current_url, root_url),
            "https://example.com/contact",
        )
        self.assertIsNone(resolve_crawlable_url("https://external.example.org/about", current_url, root_url))
        self.assertIsNone(resolve_crawlable_url("/privacy", current_url, root_url))
        self.assertIsNone(resolve_crawlable_url("/brochure.pdf", current_url, root_url))
        self.assertIsNone(resolve_crawlable_url("mailto:sales@example.com", current_url, root_url))
        self.assertIsNone(resolve_crawlable_url("#contact", current_url, root_url))

    def test_relevant_pages_rank_before_generic_pages(self) -> None:
        ranked = sorted(
            [
                "https://example.com/random/company-news",
                "https://example.com/about",
                "https://example.com/products/platform",
            ],
            key=rank_url_for_crawl,
        )

        self.assertEqual(ranked[0], "https://example.com/about")

    def test_text_extraction_removes_boilerplate_and_keeps_company_context(self) -> None:
        html = """
        <html>
          <head><title>Example AI</title></head>
          <body>
            <nav>Login Careers Privacy</nav>
            <div class="cookie-banner">Accept all cookies to continue</div>
            <main>
              <h1>Example AI Revenue Platform</h1>
              <p>Example AI helps enterprise marketing teams turn customer context into relevant outbound campaigns and sales enablement assets.</p>
              <p>Example AI helps enterprise marketing teams turn customer context into relevant outbound campaigns and sales enablement assets.</p>
              <ul>
                <li>Automated customer research and campaign generation for go-to-market teams.</li>
              </ul>
            </main>
            <footer>All rights reserved. Privacy policy.</footer>
          </body>
        </html>
        """

        page = extract_text_from_html(html, "https://example.com", seen_text=set())
        combined_text = " ".join((*page.headings, *page.paragraphs, *page.bullets))

        self.assertEqual(page.title, "Example AI")
        self.assertIn("Example AI Revenue Platform", combined_text)
        self.assertIn("enterprise marketing teams", combined_text)
        self.assertNotIn("Accept all cookies", combined_text)
        self.assertNotIn("Login Careers Privacy", combined_text)
        self.assertGreaterEqual(len(page.paragraphs), 1)

    def test_text_extraction_handles_nested_removed_nodes(self) -> None:
        html = """
        <html>
          <head><title>Nested Example</title></head>
          <body>
            <section class="cookie-consent-modal">
              <div>
                <p>Accept all cookies before reading anything useful.</p>
              </div>
            </section>
            <main>
              <h1>Enterprise AI Marketing Automation</h1>
              <p>Acme AI turns account research, product positioning, and customer context into campaign briefs for enterprise marketing teams.</p>
            </main>
          </body>
        </html>
        """

        page = extract_text_from_html(html, "https://example.com", seen_text=set())
        combined_text = " ".join((*page.headings, *page.paragraphs, *page.bullets))

        self.assertIn("Enterprise AI Marketing Automation", combined_text)
        self.assertIn("campaign briefs", combined_text)
        self.assertNotIn("Accept all cookies", combined_text)


if __name__ == "__main__":
    unittest.main()
