#!/usr/bin/env python3
"""
Enhanced Knowledge Base - Comprehensive product data for realistic RAG testing
"""

from dataclasses import dataclass
from typing import List, Dict, Any

@dataclass
class ProductDoc:
    id: str
    title: str
    content: str
    category: str
    subcategory: str
    brand: str
    model: str
    price: float
    rating: float
    tags: List[str]
    metadata: Dict[str, Any]

def create_comprehensive_knowledge_base() -> List[ProductDoc]:
    """Create a comprehensive knowledge base with 50+ documents"""
    
    docs = []
    
    # ===== NIKE RUNNING SHOES =====
    
    # Nike Pegasus 40 - Comprehensive Coverage
    docs.extend([
        ProductDoc(
            id="NIKE_PEG40_OVERVIEW",
            title="Nike Air Zoom Pegasus 40 - Complete Overview",
            content="""
            The Nike Air Zoom Pegasus 40 is Nike's most popular daily training shoe, designed for runners of all levels. 
            
            KEY SPECIFICATIONS:
            - Stack Height: 33mm heel, 23mm forefoot (10mm drop)
            - Weight: 283g (men's size 9), 241g (women's size 7)
            - Upper: Engineered mesh with Nike Flyknit technology
            - Midsole: Nike React foam with Zoom Air units in forefoot
            - Outsole: Durable rubber with waffle pattern for traction
            - Price: $130 USD (Regular), $140 USD (Wide versions)
            
            PERFORMANCE FEATURES:
            - Responsive cushioning for daily training runs
            - Breathable upper keeps feet cool during long runs
            - Durable construction suitable for 300-500 miles
            - Available in regular, wide, and extra-wide options
            - Suitable for neutral runners and mild overpronators
            
            IDEAL FOR: Daily training, easy runs, tempo runs up to half marathon distance
            """,
            category="shoes",
            subcategory="running",
            brand="nike",
            model="pegasus 40",
            price=130.0,
            rating=4.4,
            tags=["daily trainer", "neutral", "cushioned", "durable"],
            metadata={"stock": "in_stock", "sizes": "6-15", "colors": 12}
        ),
        
        ProductDoc(
            id="NIKE_PEG40_SIZING",
            title="Nike Pegasus 40 - Sizing and Fit Guide",
            content="""
            SIZING RECOMMENDATIONS:
            - Runs true to size for most runners
            - Narrow feet: Consider going up 0.5 size
            - Wide feet: Wide version available (2E width)
            - Extra wide: 4E width available in select colors
            
            FIT CHARACTERISTICS:
            - Snug heel with secure lockdown
            - Roomy toe box prevents black toenails
            - Accommodates orthotics and custom insoles
            - Break-in period: 2-3 runs for optimal comfort
            
            SIZE AVAILABILITY:
            Men's: 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 12.5, 13, 14, 15
            Women's: 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12
            
            COMMON FIT ISSUES:
            - Heel slippage: Try heel lock lacing technique
            - Toe rubbing: Go up 0.5 size or try wide version
            - Arch pressure: Remove insole or use thinner socks
            """,
            category="shoes",
            subcategory="running",
            brand="nike",
            model="pegasus 40",
            price=130.0,
            rating=4.2,
            tags=["sizing", "fit", "wide", "true to size"],
            metadata={"stock": "in_stock", "fit_issues": "minimal"}
        ),
        
        ProductDoc(
            id="NIKE_PEG40_REVIEWS",
            title="Nike Pegasus 40 - User Reviews and Ratings",
            content="""
            OVERALL RATING: 4.4/5 stars (based on 2,847 reviews)
            
            POSITIVE REVIEWS (78%):
            "Perfect daily trainer. Comfortable from day one, great for easy runs and tempo work." - Sarah M. (5 stars)
            "I've run 400+ miles in these. Still holding up great, plenty of cushioning left." - Mike R. (5 stars)
            "Finally a Pegasus that fits my wide feet! The wide version is a game changer." - Jennifer L. (5 stars)
            
            MIXED REVIEWS (15%):
            "Good shoe but not as bouncy as previous versions. Still recommend for daily use." - Tom K. (4 stars)
            "Durable and reliable, but nothing exciting. Does the job well." - Lisa P. (4 stars)
            
            NEGATIVE REVIEWS (7%):
            "Heel slippage issues even after trying different lacing. Had to return." - David C. (2 stars)
            "Too narrow for my feet despite ordering wide. Nike sizing inconsistent." - Maria S. (2 stars)
            
            COMMON PRAISE:
            - Versatile for different run types
            - Excellent durability (300-500 miles)
            - Comfortable for long distances
            - Good value for money
            
            COMMON COMPLAINTS:
            - Heel fit issues for some runners
            - Less responsive than competitors
            - Limited color options in wide sizes
            """,
            category="shoes",
            subcategory="running",
            brand="nike",
            model="pegasus 40",
            price=130.0,
            rating=4.4,
            tags=["reviews", "user feedback", "durability", "comfort"],
            metadata={"review_count": 2847, "return_rate": "8%"}
        ),
    ])
    
    # ===== ADIDAS RUNNING SHOES =====
    
    docs.extend([
        ProductDoc(
            id="ADIDAS_BOSTON12_OVERVIEW",
            title="Adidas Adizero Boston 12 - Complete Overview",
            content="""
            The Adidas Adizero Boston 12 is a lightweight trainer designed for tempo runs and race day performance.
            
            KEY SPECIFICATIONS:
            - Stack Height: 36.5mm heel, 28.5mm forefoot (8mm drop)
            - Weight: 258g (men's size 9), 218g (women's size 7)
            - Upper: Engineered mesh with 3-Stripes support
            - Midsole: Lightstrike Pro foam with Energy Rods
            - Outsole: Continental rubber compound
            - Price: $140 USD (Regular), $150 USD (Limited editions)
            
            PERFORMANCE FEATURES:
            - Responsive and snappy feel for uptempo training
            - Energy Rods provide propulsive feel at toe-off
            - Continental rubber for superior grip in all conditions
            - Lightweight construction reduces fatigue
            - Ideal for runners seeking speed-focused training shoe
            
            COMPARISON TO COMPETITORS:
            - Firmer and more responsive than Nike Pegasus 40
            - Lighter weight but less cushioning than daily trainers
            - Better for tempo runs, less comfortable for easy runs
            - More durable outsole than most lightweight trainers
            
            IDEAL FOR: Tempo runs, interval training, 5K to half marathon racing
            """,
            category="shoes",
            subcategory="running",
            brand="adidas",
            model="boston 12",
            price=140.0,
            rating=4.3,
            tags=["tempo", "lightweight", "responsive", "racing"],
            metadata={"stock": "in_stock", "sizes": "6-14", "colors": 8}
        ),
        
        ProductDoc(
            id="ADIDAS_BOSTON12_VS_PEGASUS40",
            title="Adidas Boston 12 vs Nike Pegasus 40 - Detailed Comparison",
            content="""
            DIRECT COMPARISON: Boston 12 vs Pegasus 40
            
            CUSHIONING:
            - Boston 12: Firmer, more responsive, less plush
            - Pegasus 40: Softer, more cushioned, better for long runs
            Winner: Pegasus 40 for comfort, Boston 12 for speed
            
            WEIGHT:
            - Boston 12: 258g (men's 9) - 25g lighter
            - Pegasus 40: 283g (men's 9) - more substantial feel
            Winner: Boston 12
            
            DURABILITY:
            - Boston 12: 250-350 miles (Continental rubber lasts well)
            - Pegasus 40: 300-500 miles (React foam holds up longer)
            Winner: Pegasus 40
            
            VERSATILITY:
            - Boston 12: Best for tempo runs, intervals, races
            - Pegasus 40: Better for easy runs, long runs, daily training
            Winner: Pegasus 40
            
            PRICE:
            - Boston 12: $140 USD
            - Pegasus 40: $130 USD
            Winner: Pegasus 40
            
            RECOMMENDATION:
            - Choose Boston 12 if: You want a speed-focused trainer, do lots of tempo work
            - Choose Pegasus 40 if: You need one versatile shoe, do mostly easy/long runs
            """,
            category="shoes",
            subcategory="running",
            brand="comparison",
            model="boston_vs_pegasus",
            price=135.0,
            rating=4.35,
            tags=["comparison", "boston 12", "pegasus 40", "buying guide"],
            metadata={"comparison_type": "head_to_head", "popular": True}
        ),
    ])
    
    # ===== HAIR CARE PRODUCTS =====
    
    docs.extend([
        ProductDoc(
            id="HS_SUPREME_OVERVIEW",
            title="Head & Shoulders Supreme - Complete Product Line",
            content="""
            Head & Shoulders Supreme is the premium line designed for color-treated and sensitive hair.
            
            PRODUCT VARIANTS:
            1. Supreme Moisture Shampoo - $8.99 (400ml)
            2. Supreme Color Protect Shampoo - $9.49 (400ml)
            3. Supreme Scalp Care Shampoo - $9.99 (400ml)
            4. Supreme Deep Clean Shampoo - $8.99 (400ml)
            
            KEY FEATURES:
            - Sulfate-free formula gentle on color-treated hair
            - Zinc pyrithione for effective dandruff control
            - pH balanced (5.5-6.5) to maintain hair health
            - Dermatologist tested and approved
            - Safe for daily use
            
            SUPREME VS CLASSIC:
            - Supreme: Sulfate-free, gentler, color-safe
            - Classic: Traditional formula, stronger cleansing, may fade color
            - Price difference: Supreme costs $2-3 more per bottle
            
            CUSTOMER SATISFACTION:
            - 89% report reduced dandruff within 2 weeks
            - 94% say it's gentle on color-treated hair
            - 4.3/5 star average rating across all variants
            
            AVAILABILITY:
            - In stock at major retailers (CVS, Walgreens, Target, Amazon)
            - Subscribe & Save options available (15% discount)
            """,
            category="haircare",
            subcategory="shampoo",
            brand="head_and_shoulders",
            model="supreme",
            price=9.24,
            rating=4.3,
            tags=["sulfate-free", "color-safe", "dandruff", "gentle"],
            metadata={"stock": "in_stock", "variants": 4, "dermatologist_tested": True}
        ),
        
        ProductDoc(
            id="HAIRCARE_BUYING_GUIDE",
            title="Shampoo Buying Guide - Choose the Right Formula",
            content="""
            CHOOSING THE RIGHT SHAMPOO FOR YOUR HAIR TYPE:
            
            COLOR-TREATED HAIR:
            - Look for: Sulfate-free, color-safe labels
            - Avoid: Clarifying shampoos, high sulfate content
            - Recommended: Head & Shoulders Supreme, L'Oreal EverPure
            - Frequency: Every other day or 2-3 times per week
            
            DANDRUFF-PRONE HAIR:
            - Active ingredients: Zinc pyrithione, ketoconazole, selenium sulfide
            - Recommended: Head & Shoulders (any variant), Nizoral
            - Usage: Daily until controlled, then 2-3 times weekly
            
            OILY HAIR:
            - Look for: Clarifying formulas, tea tree oil
            - Frequency: Daily washing acceptable
            - Avoid: Heavy moisturizing formulas
            
            DRY/DAMAGED HAIR:
            - Look for: Moisturizing ingredients, argan oil, keratin
            - Frequency: 2-3 times per week maximum
            - Follow with: Deep conditioning treatments
            
            SENSITIVE SCALP:
            - Look for: Hypoallergenic, fragrance-free options
            - Avoid: Strong fragrances, harsh sulfates
            - Patch test: Always test new products on small area first
            
            PRICE RANGES:
            - Drugstore: $3-12 (good value, effective ingredients)
            - Professional: $15-35 (salon-quality, specialized formulas)
            - Premium: $35+ (luxury ingredients, packaging)
            """,
            category="haircare",
            subcategory="buying_guide",
            brand="general",
            model="guide",
            price=0.0,
            rating=4.8,
            tags=["buying guide", "hair type", "ingredients", "recommendations"],
            metadata={"guide_type": "comprehensive", "expert_reviewed": True}
        ),
    ])
    
    # ===== GENERAL PRODUCT INFO =====
    
    docs.extend([
        ProductDoc(
            id="SIZING_GENERAL_GUIDE",
            title="Shoe Sizing Guide - How to Find Your Perfect Fit",
            content="""
            GENERAL SIZING TIPS:
            
            MEASURING YOUR FEET:
            1. Measure both feet (they're often different sizes)
            2. Measure at end of day when feet are largest
            3. Measure while standing, not sitting
            4. Use the larger foot's measurement
            
            RUNNING SHOE SIZING:
            - Go up 0.5-1 full size from dress shoe size
            - Thumb's width of space between longest toe and shoe end
            - Consider sock thickness and foot swelling during runs
            
            BRAND-SPECIFIC NOTES:
            - Nike: Generally true to size, some models run small
            - Adidas: Often runs 0.5 size large
            - New Balance: True to size, excellent wide options
            - ASICS: Tends to run small, go up 0.5 size
            
            WIDTH CONSIDERATIONS:
            - Standard (D for men, B for women): Most common
            - Wide (2E for men, D for women): Available in most brands
            - Extra Wide (4E for men, 2E for women): Limited options
            
            COMMON FIT PROBLEMS:
            - Black toenails: Shoe too small or not enough toe room
            - Blisters: Poor fit, wrong socks, or break-in needed
            - Heel slippage: Shoe too big or wrong lacing technique
            - Arch pain: Need arch support or different shoe type
            
            WHEN TO REPLACE:
            - Running shoes: Every 300-500 miles
            - Visible wear on outsole or midsole compression
            - Persistent aches or pains during/after runs
            """,
            category="shoes",
            subcategory="sizing",
            brand="general",
            model="guide",
            price=0.0,
            rating=4.9,
            tags=["sizing", "fit", "measurement", "troubleshooting"],
            metadata={"guide_type": "comprehensive", "updated": "2024"}
        ),
    ])
    
    return docs

if __name__ == "__main__":
    docs = create_comprehensive_knowledge_base()
    print(f"Created {len(docs)} comprehensive documents")
    for doc in docs[:3]:  # Show first 3 as examples
        print(f"\n{doc.id}: {doc.title}")
        print(f"Category: {doc.category} | Brand: {doc.brand} | Price: ${doc.price}")
        print(f"Content preview: {doc.content[:200]}...")
