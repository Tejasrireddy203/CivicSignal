
from flask import Flask, render_template, request, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime, timedelta

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

app.config["SECRET_KEY"] = "civicsignal-development-key"
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///civicsignal.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"


# User database table
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    is_admin = db.Column(db.Boolean, default=False)

    complaints = db.relationship("Complaint", backref="user", lazy=True)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


# Complaint database table
class Complaint(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    description = db.Column(db.Text, nullable=False)
    category = db.Column(db.String(100), default="Unclassified")
    location = db.Column(db.String(250), nullable=False)
    status = db.Column(db.String(50), default="Submitted")
    priority_score = db.Column(db.Float, default=0)
    image_filename = db.Column(db.String(200), nullable=True)
    assigned_department = db.Column(db.String(100), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)

# Track when an admin last viewed each department
class DepartmentView(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    admin_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    department = db.Column(db.String(100), nullable=False)
    last_viewed_at = db.Column(db.DateTime, default=datetime.utcnow)

    __table_args__ = (
        db.UniqueConstraint(
            "admin_id",
            "department",
            name="unique_admin_department_view"
        ),
    )

# Track the actual resolution status of civic hotspots
class HotspotReview(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    location_key = db.Column(db.String(250), unique=True, nullable=False)
    location_name = db.Column(db.String(250), nullable=False)
    status = db.Column(
        db.String(50),
        default="Needs Investigation"
    )
    action_notes = db.Column(db.Text, nullable=True)
    updated_at = db.Column(
        db.DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow
    )
    updated_by = db.Column(
        db.Integer,
        db.ForeignKey("user.id"),
        nullable=True
    )
    # CivicSignal departments
DEPARTMENTS = [
    "Drainage Department",
    "Water Supply Department",
    "Road Maintenance Department",
    "Streetlight Department",
    "Waste Management Department",
    "Other"
]

# Automatically map complaint categories to departments
CATEGORY_DEPARTMENT_MAP = {
    "Drainage": "Drainage Department",
    "Water Supply": "Water Supply Department",
    "Road Damage": "Road Maintenance Department",
    "Streetlight": "Streetlight Department",
    "Garbage": "Waste Management Department",
    "Other": "Other"
}

# Load logged-in user
@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


# Home page
@app.route("/")
def home():
    return render_template("home.html")


# Citizen registration
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not username or not email or not password:
            flash("Please fill in all fields.")
            return redirect(url_for("register"))

        if len(password) < 8:
            flash("Password must contain at least 8 characters.")
            return redirect(url_for("register"))

        existing_user = User.query.filter(
            (User.username == username) | (User.email == email)
        ).first()

        if existing_user:
            flash("Username or email already registered.")
            return redirect(url_for("register"))

        new_user = User(username=username, email=email)
        new_user.set_password(password)

        db.session.add(new_user)
        db.session.commit()

        flash("Registration successful! Please log in.")
        return redirect(url_for("login"))

    return render_template("regis.html")


# Citizen login
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        user = User.query.filter_by(email=email).first()

        if user and user.check_password(password):
            login_user(user)

            if user.is_admin:
               return redirect(url_for("admin_dashboard"))

            return redirect(url_for("dashboard"))
            

        flash("Invalid email or password.")

    return render_template("login.html")


# Citizen dashboard

# Citizen dashboard
@app.route("/dashboard")
@login_required
def dashboard():
    complaints = Complaint.query.filter_by(
        user_id=current_user.id
    ).order_by(Complaint.created_at.desc()).all()

    return render_template(
        "dashboard.html",
        complaints=complaints
    )

# Admin dashboard - department overview
@app.route("/admin")
@login_required
def admin_dashboard():

    if not current_user.is_admin:
        flash("You do not have permission to access the admin dashboard.")
        return redirect(url_for("dashboard"))

    # Automatically assign existing unassigned complaints
    unassigned_complaints = Complaint.query.filter(
        Complaint.assigned_department.is_(None)
    ).all()

    for complaint in unassigned_complaints:
        complaint.assigned_department = CATEGORY_DEPARTMENT_MAP.get(
            complaint.category, "Other"
        )

    now = datetime.utcnow()

    # Create department-view records for this admin if they don't exist
    for department in DEPARTMENTS:
        view = DepartmentView.query.filter_by(
            admin_id=current_user.id,
            department=department
        ).first()

        if view is None:
            view = DepartmentView(
                admin_id=current_user.id,
                department=department,
                last_viewed_at=now
            )
            db.session.add(view)

    db.session.commit()

    # Calculate total and new complaints for each department
    department_cards = []

    for department in DEPARTMENTS:
        view = DepartmentView.query.filter_by(
            admin_id=current_user.id,
            department=department
        ).first()

        total_count = Complaint.query.filter_by(
            assigned_department=department
        ).count()

        new_count = Complaint.query.filter(
            Complaint.assigned_department == department,
            Complaint.created_at > view.last_viewed_at
        ).count()

        department_cards.append({
            "name": department,
            "total": total_count,
            "new_count": new_count
        })

    return render_template(
        "admin.html",
        departments=department_cards,
        department_selected=None,
        complaints=[]
    )


# Open complaints belonging to a selected department
@app.route("/admin/department/<path:department>")
@login_required
def department_complaints(department):

    if not current_user.is_admin:
        flash("You do not have permission to access this page.")
        return redirect(url_for("dashboard"))

    if department not in DEPARTMENTS:
        flash("Invalid department.")
        return redirect(url_for("admin_dashboard"))

    now = datetime.utcnow()

    view = DepartmentView.query.filter_by(
        admin_id=current_user.id,
        department=department
    ).first()

    if view is None:
        view = DepartmentView(
            admin_id=current_user.id,
            department=department,
            last_viewed_at=now
        )
        db.session.add(view)
    else:
        view.last_viewed_at = now

    db.session.commit()

    # Display department complaints by highest priority first
    complaints = Complaint.query.filter_by(
        assigned_department=department
    ).order_by(
        Complaint.priority_score.desc(),
        Complaint.created_at.asc()
    ).all()

    return render_template(
        "admin.html",
        departments=None,
        department_selected=department,
        complaints=complaints
    )


# Civic Hotspot Intelligence Dashboard
@app.route("/admin/hotspots")
@login_required
def admin_hotspots():

    if not current_user.is_admin:
        flash("You do not have permission to access this page.")
        return redirect(url_for("dashboard"))

    hotspots = detect_civic_hotspots()
    # Retrieve saved review information for each hotspot
    for hotspot in hotspots:

        location_key = hotspot["location"].strip().lower()

        review = HotspotReview.query.filter_by(
            location_key=location_key
        ).first()

        if review:
            hotspot["review_status"] = review.status
            hotspot["action_notes"] = review.action_notes
        else:
            hotspot["review_status"] = "Needs Investigation"
            hotspot["action_notes"] = ""
    return render_template(
        "hotspots.html",
        hotspots=hotspots
    )


# Update hotspot investigation status
@app.route("/admin/hotspots/review", methods=["POST"])
@login_required
def update_hotspot_review():

    if not current_user.is_admin:
        flash("You do not have permission to update hotspots.")
        return redirect(url_for("dashboard"))

    location_name = request.form.get(
        "location_name", ""
    ).strip()

    status = request.form.get("status", "").strip()

    action_notes = request.form.get(
        "action_notes", ""
    ).strip()

    allowed_statuses = [
        "Needs Investigation",
        "Investigation Ongoing",
        "Maintenance Planned",
        "Verified Fixed"
    ]

    if not location_name:
        flash("Invalid hotspot location.")
        return redirect(url_for("admin_hotspots"))

    if status not in allowed_statuses:
        flash("Invalid hotspot status.")
        return redirect(url_for("admin_hotspots"))

    location_key = location_name.lower()

    review = HotspotReview.query.filter_by(
        location_key=location_key
    ).first()

    if review is None:
        review = HotspotReview(
            location_key=location_key,
            location_name=location_name
        )
        db.session.add(review)

    review.status = status
    review.action_notes = action_notes
    review.updated_by = current_user.id
    review.updated_at = datetime.utcnow()

    db.session.commit()

    flash(f"Hotspot review updated for {location_name}.")

    return redirect(url_for("admin_hotspots"))


# Update complaint status
@app.route("/update_status/<int:complaint_id>", methods=["POST"])
@login_required
def update_status(complaint_id):
    if not current_user.is_admin:
        flash("You do not have permission to update complaints.")
        return redirect(url_for("dashboard"))

    complaint = db.session.get(Complaint, complaint_id)

    if complaint is None:
        flash("Complaint not found.")
        return redirect(url_for("admin_dashboard"))

    new_status = request.form.get("status")
    allowed_statuses = ["Submitted", "Under Review", "In Progress", "Resolved"]

    if new_status not in allowed_statuses:
        flash("Invalid status.")
        return redirect(url_for("admin_dashboard"))

    complaint.status = new_status
    db.session.commit()

    flash(f"Complaint #{complaint.id} status updated.")
    return redirect(url_for("admin_dashboard"))

# Assign department to complaint
@app.route("/assign_department/<int:complaint_id>", methods=["POST"])
@login_required
def assign_department(complaint_id):
    if not current_user.is_admin:
        flash("You do not have permission to assign departments.")
        return redirect(url_for("dashboard"))

    complaint = db.session.get(Complaint, complaint_id)

    if complaint is None:
        flash("Complaint not found.")
        return redirect(url_for("admin_dashboard"))

    department = request.form.get("department")

    allowed_departments = [
        "Drainage Department",
        "Water Supply Department",
        "Road Maintenance Department",
        "Streetlight Department",
        "Waste Management Department",
        "Other"
    ]

    if department not in allowed_departments:
        flash("Invalid department.")
        return redirect(url_for("admin_dashboard"))

    complaint.assigned_department = department
    db.session.commit()

    flash(f"Department assigned to complaint #{complaint.id}.")
    return redirect(url_for("admin_dashboard"))

# Automatic complaint classification
def classify_complaint(title, description):
    text = (title + " " + description).lower()

    categories = {
        "Drainage": [
            "drain", "drainage", "sewage",
            "blocked drain", "blocked drainage",
            "overflowing sewage", "sewage water"
        ],
        "Water Supply": [
            "water shortage", "no water",
            "water leakage", "pipeline leak",
            "water supply"
        ],
        "Streetlight": [
            "streetlight", "street light", "lamp",
            "dark street", "light not working"
        ],
        "Garbage": [
            "garbage", "waste", "trash", "dustbin",
            "rubbish", "overflowing bin"
        ],
        "Road Damage": [
            "pothole", "crack", "broken road",
            "damaged road", "road damage"
        ]
    }

    for category, keywords in categories.items():
        if any(keyword in text for keyword in keywords):
            return category

    return "Other"


# Possible duplicate complaint detection
def find_possible_duplicate(title, description, location):

    new_text = title + " " + description

    # Retrieve existing complaints
    existing_complaints = Complaint.query.all()

    matching_complaints = []

    # Compare locations
    for complaint in existing_complaints:
        if complaint.location.strip().lower() == location.strip().lower():
            matching_complaints.append(complaint)

    if not matching_complaints:
        return None

    # Prepare existing complaint descriptions
    old_texts = [
        complaint.title + " " + complaint.description
        for complaint in matching_complaints
    ]

    all_texts = old_texts + [new_text]

    # Convert text into numerical vectors
    vectorizer = TfidfVectorizer(stop_words="english")

    try:
        vectors = vectorizer.fit_transform(all_texts)
    except ValueError:
        return None

    # Calculate similarity
    similarities = cosine_similarity(
        vectors[-1],
        vectors[:-1]
    ).flatten()

    best_index = similarities.argmax()
    best_score = similarities[best_index]

    # Identify possible duplicates
    if best_score >= 0.50:
        return matching_complaints[best_index], best_score

    return None


# Calculate complaint priority score
def calculate_priority_score(complaint):

    # Severity weights for different complaint categories
    severity_weights = {
        "Road Damage": 30,
        "Streetlight": 15,
        "Garbage": 15,
        "Water Supply": 30,
        "Drainage": 30,
        "Other": 10
    }

    severity_score = severity_weights.get(
        complaint.category, 10
    )

    # Count complaints with the same category and location
    all_complaints = Complaint.query.all()

    report_count = sum(
        1 for item in all_complaints
        if item.category == complaint.category
        and item.location.strip().lower()
        == complaint.location.strip().lower()
    )

    report_score = min(report_count * 5, 25)

    # Calculate how many days the complaint has remained
    age_days = max(
        (datetime.utcnow() - complaint.created_at).days, 0
    )

    age_score = min(age_days, 30)

    return severity_score + report_score + age_score



# Civic Hotspot Intelligence
def detect_civic_hotspots():

    # Consider unresolved complaints from the last 90 days
    cutoff_date = datetime.utcnow() - timedelta(days=90)

    complaints = Complaint.query.filter(
        Complaint.status != "Resolved",
        Complaint.created_at >= cutoff_date
    ).all()

    # Group complaints by location
    location_groups = {}

    for complaint in complaints:
        location_key = complaint.location.strip().lower()

        if location_key not in location_groups:
            location_groups[location_key] = []

        location_groups[location_key].append(complaint)

    hotspots = []

    for location, reports in location_groups.items():

        # Count different complaint categories
        categories = set(
            report.category for report in reports
        )

        # Count unique citizens reporting problems
        unique_citizens = set(
            report.user_id for report in reports
        )

        # Identify locations with recurring or varied problems
        if len(reports) < 3 and len(categories) < 2:
            continue

        # Count recent complaints (last 30 days)
        recent_cutoff = datetime.utcnow() - timedelta(days=30)

        recent_reports = [
            report for report in reports
            if report.created_at >= recent_cutoff
        ]

        # Calculate risk score using four factors
        frequency_score = min(len(reports) * 5, 30)
        diversity_score = min(len(categories) * 5, 20)
        citizen_score = min(len(unique_citizens) * 5, 30)
        recent_score = min(len(recent_reports) * 2, 20)

        risk_score = (
            frequency_score
            + diversity_score
            + citizen_score
            + recent_score
        )

        if risk_score >= 70:
            risk_level = "High"
        elif risk_score >= 40:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        # Recommend departments based on detected categories
        departments = sorted(set(
            CATEGORY_DEPARTMENT_MAP.get(category, "Other")
            for category in categories
        ))

        hotspots.append({
            "location": reports[0].location,
            "total_reports": len(reports),
            "unique_citizens": len(unique_citizens),
            "categories": sorted(categories),
            "recent_reports": len(recent_reports),
            "risk_score": risk_score,
            "risk_level": risk_level,

            # Individual risk factor scores
            "frequency_score": frequency_score,
            "diversity_score": diversity_score,
            "citizen_score": citizen_score,
            "recent_score": recent_score,
            "departments": departments
        })

    # Show highest-risk locations first
    hotspots.sort(
        key=lambda item: item["risk_score"],
        reverse=True
    )

    return hotspots


# Submit a civic complaint
@app.route("/report", methods=["GET", "POST"])
@login_required
def report():
    if request.method == "POST":
        title = request.form.get("title", "").strip()
        description = request.form.get("description", "").strip()
        category = classify_complaint(title, description)
        location = request.form.get("location", "").strip()

        if not all([title, description, location]):
            flash("Please fill in all fields.")
            return redirect(url_for("report"))
        possible_duplicate = find_possible_duplicate(
            title, description, location
        )

        if possible_duplicate:
            existing, score = possible_duplicate
            flash(
                f"Warning! This complaint may be a duplicate of "
                f"complaint #{existing.id} ({score:.0%} similarity)."
            )

        new_complaint = Complaint(
    title=title,
    description=description,
    category=category,
    location=location,
    assigned_department=CATEGORY_DEPARTMENT_MAP.get(category, "Other"),
    user_id=current_user.id
)

        db.session.add(new_complaint)
        db.session.commit()

        # Calculate and save complaint priority
        new_complaint.priority_score = calculate_priority_score(new_complaint)
        db.session.commit()

        flash("Your complaint has been submitted successfully!")
        return redirect(url_for("dashboard"))

    return render_template("report.html")



# Logout
@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been logged out.")
    return redirect(url_for("login"))


# Run application
if __name__ == "__main__":
    with app.app_context():
        db.create_all()

    print("CivicSignal database initialized successfully!")
    app.run(debug=True)
