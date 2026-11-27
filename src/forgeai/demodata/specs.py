"""Specifications of the two demo document sets.

The KEY FACTS are decided here, in code, so the ground truth is exact.
The LLM only writes the surrounding prose; code verifies every key fact made it in.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class KeyFact:
    statement: str  # the exact sentence the document must contain
    check: str  # a short exact phrase we search for to verify it


@dataclass(frozen=True)
class DocSpec:
    file_name: str
    title: str
    purpose: str
    sections: tuple[str, ...]
    key_facts: tuple[KeyFact, ...]
    target_words: int = 450


@dataclass(frozen=True)
class DemoSet:
    name: str
    company: str
    brief: str
    documents: tuple[DocSpec, ...]
    with_catalogue: bool = False


COMPANY = "Oceanic Shipping Services"

# ---------------------------------------------------------------- HR policy set
LEAVE_POLICY = DocSpec(
    file_name="leave_policy.pdf",
    title="Leave Policy for Shore Staff",
    purpose="Explains the types of leave available to shore-based employees and how to apply.",
    sections=(
        "Purpose and scope",
        "Annual leave",
        "Sick leave",
        "Casual leave",
        "Parental leave",
        "Applying for leave",
    ),
    key_facts=(
        KeyFact(
            "Every permanent employee is entitled to 18 days of annual leave per calendar year.",
            "18 days of annual leave",
        ),
        KeyFact(
            "Up to 5 days of unused annual leave can be carried forward to the next year.",
            "5 days of unused annual leave",
        ),
        KeyFact(
            "Annual leave must be requested at least 7 days in advance through the HR portal.",
            "7 days in advance",
        ),
        KeyFact(
            "Employees receive 12 days of paid sick leave per year.", "12 days of paid sick leave"
        ),
        KeyFact(
            "A medical certificate is required for sick leave longer than 2 consecutive days.",
            "longer than 2 consecutive days",
        ),
        KeyFact("Employees receive 8 days of casual leave per year.", "8 days of casual leave"),
        KeyFact(
            "Casual leave cannot be combined with annual leave.",
            "cannot be combined with annual leave",
        ),
        KeyFact("Maternity leave is 26 weeks of paid leave.", "26 weeks"),
        KeyFact(
            "Paternity leave is 10 working days, to be taken within 3 months of the birth.",
            "10 working days",
        ),
        KeyFact(
            "Unapproved absence of more than 3 consecutive days is treated as unauthorised leave.",
            "more than 3 consecutive days",
        ),
    ),
)

TRAVEL_POLICY = DocSpec(
    file_name="travel_expense_policy.pdf",
    title="Travel and Expense Policy",
    purpose="Explains how business travel is booked and which expenses are reimbursed.",
    sections=(
        "Purpose and scope",
        "Booking travel",
        "Local transport",
        "Accommodation and allowances",
        "Approvals",
        "Submitting claims",
    ),
    key_facts=(
        KeyFact(
            "Taxi fares on company business are reimbursed up to Rs. 1500 per day.",
            "Rs. 1500 per day",
        ),
        KeyFact(
            "Hotel stays are reimbursed up to Rs. 4000 per night in metro cities "
            "and Rs. 2500 per night in other cities.",
            "Rs. 2500 per night",
        ),
        KeyFact("A daily allowance of Rs. 800 covers meals during business travel.", "Rs. 800"),
        KeyFact(
            "Flights shorter than 6 hours must be booked in economy class.", "shorter than 6 hours"
        ),
        KeyFact(
            "Original receipts must be submitted within 30 days of completing travel.",
            "within 30 days",
        ),
        KeyFact(
            "Any single expense above Rs. 10000 needs prior written approval "
            "from the department head.",
            "Rs. 10000",
        ),
        KeyFact(
            "Travel during approved personal leave is not reimbursed.",
            "approved personal leave is not reimbursed",
        ),
        KeyFact(
            "Approved claims are paid with the next monthly salary cycle.",
            "next monthly salary cycle",
        ),
    ),
)

CODE_OF_CONDUCT = DocSpec(
    file_name="code_of_conduct.pdf",
    title="Code of Conduct",
    purpose=(
        "Sets out expected behaviour, working hours, security rules and the disciplinary process."
    ),
    sections=(
        "Purpose",
        "Gifts and conflicts of interest",
        "Respect at work",
        "Working hours and remote work",
        "Information security",
        "Disciplinary process",
    ),
    key_facts=(
        KeyFact(
            "Employees may accept gifts worth up to Rs. 2000; "
            "anything above must be declared to HR.",
            "Rs. 2000",
        ),
        KeyFact(
            "Conflicts of interest must be declared in writing every year by 31 March.", "31 March"
        ),
        KeyFact(
            "Harassment can be reported confidentially to ethics@oceanic-shipping.example.",
            "ethics@oceanic-shipping.example",
        ),
        KeyFact(
            "Standard office hours are 9:30 am to 6:00 pm, Monday to Friday.", "9:30 am to 6:00 pm"
        ),
        KeyFact(
            "Employees may work remotely up to 2 days per week with manager approval.",
            "2 days per week",
        ),
        KeyFact(
            "The disciplinary process has three stages: verbal warning, "
            "written warning and final review.",
            "verbal warning, written warning and final review",
        ),
        KeyFact(
            "Company laptops must be locked when unattended and passwords changed every 90 days.",
            "every 90 days",
        ),
    ),
)

# ------------------------------------------------------------- ship spares set
MARINETECH_TERMS = DocSpec(
    file_name="supplier_terms_marinetech.pdf",
    title="MarineTech Supplies - Terms of Supply",
    purpose=(
        "Ordering, payment, delivery, discount, warranty and return "
        "terms of supplier MarineTech Supplies."
    ),
    sections=(
        "About the supplier",
        "Ordering and payment",
        "Delivery",
        "Discounts",
        "Warranty and returns",
    ),
    key_facts=(
        KeyFact(
            "MarineTech Supplies offers payment terms of net 30 days from the invoice date.",
            "net 30 days",
        ),
        KeyFact("The minimum order value for MarineTech Supplies is USD 500.", "USD 500"),
        KeyFact(
            "Standard delivery is available to Singapore, Rotterdam and Mumbai ports.",
            "Singapore, Rotterdam and Mumbai",
        ),
        KeyFact(
            "Urgent delivery within 72 hours carries a surcharge of 15 percent.",
            "surcharge of 15 percent",
        ),
        KeyFact("All parts carry a warranty of 12 months from delivery.", "warranty of 12 months"),
        KeyFact(
            "Orders above USD 10000 receive a bulk discount of 5 percent.",
            "bulk discount of 5 percent",
        ),
        KeyFact(
            "Unused parts can be returned within 14 days with a 10 percent restocking fee.",
            "within 14 days",
        ),
    ),
)

BLUEWAVE_TERMS = DocSpec(
    file_name="supplier_terms_bluewave.pdf",
    title="BlueWave Marine - Terms of Supply",
    purpose=(
        "Ordering, payment, delivery, discount, warranty and return "
        "terms of supplier BlueWave Marine."
    ),
    sections=(
        "About the supplier",
        "Ordering and payment",
        "Delivery",
        "Discounts",
        "Warranty and returns",
    ),
    key_facts=(
        KeyFact(
            "BlueWave Marine offers payment terms of net 45 days from the invoice date.",
            "net 45 days",
        ),
        KeyFact("The minimum order value for BlueWave Marine is USD 1000.", "USD 1000"),
        KeyFact(
            "Standard delivery is available to Singapore, Dubai and Mumbai ports.",
            "Singapore, Dubai and Mumbai",
        ),
        KeyFact(
            "Urgent delivery within 48 hours carries a surcharge of 20 percent.",
            "surcharge of 20 percent",
        ),
        KeyFact("All parts carry a warranty of 18 months from delivery.", "warranty of 18 months"),
        KeyFact(
            "Orders above USD 15000 receive a bulk discount of 7 percent.",
            "bulk discount of 7 percent",
        ),
        KeyFact(
            "Returns are accepted within 30 days without a restocking fee.",
            "without a restocking fee",
        ),
    ),
)

DEMO_SETS: dict[str, DemoSet] = {
    "hr_policy": DemoSet(
        name="hr_policy",
        company=COMPANY,
        brief="I need an assistant that answers HR policy questions for shore staff.",
        documents=(LEAVE_POLICY, TRAVEL_POLICY, CODE_OF_CONDUCT),
    ),
    "ship_spares": DemoSet(
        name="ship_spares",
        company=COMPANY,
        brief=(
            "I need a procurement assistant that helps vessel superintendents find ship spare "
            "parts in our catalogue, check prices, stock and lead times, and compare our "
            "suppliers' ordering terms. It should also work out order totals."
        ),
        documents=(MARINETECH_TERMS, BLUEWAVE_TERMS),
        with_catalogue=True,
    ),
}
