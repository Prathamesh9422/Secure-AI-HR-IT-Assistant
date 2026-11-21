"""Verify the restricted PostgreSQL login using fictional employee E102."""

import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv


def main() -> int:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    if os.getenv("DB_USER") != "secure_hr_it_app" or not os.getenv("DB_PASSWORD"):
        print("Set DB_USER to secure_hr_it_app and fill in DB_PASSWORD in .env.")
        return 1

    try:
        with psycopg.connect(
            host=os.getenv("DB_HOST", "127.0.0.1"),
            port=os.getenv("DB_PORT", "5432"),
            dbname=os.getenv("DB_NAME", "secure_hr_it"),
            user=os.environ["DB_USER"],
            password=os.environ["DB_PASSWORD"],
            connect_timeout=5,
        ) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT current_user,
                           has_any_column_privilege('public.employees', 'INSERT, UPDATE'),
                           has_table_privilege('public.employees', 'DELETE, TRUNCATE')
                    """
                )
                login, can_write_column, can_remove_rows = cursor.fetchone()
                if login != "secure_hr_it_app" or can_write_column or can_remove_rows:
                    print("Permission check failed. Review the application login's grants.")
                    return 1

                cursor.execute(
                    "SELECT leave_balance FROM public.employees WHERE employee_id = %s",
                    ("E102",),
                )
                row = cursor.fetchone()
    except psycopg.OperationalError:
        print("Could not connect. Check that PostgreSQL is running and the .env login settings are correct.")
        return 1
    except psycopg.Error:
        print("Database check failed. Verify the employees table and the application login's read permissions.")
        return 1

    if row != (8,):
        print("Verification failed. Expected 8 days of leave for E102.")
        return 1

    print("Connected as secure_hr_it_app.")
    print("Employee table write permissions: denied.")
    print("E102 leave balance: 8 days.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
