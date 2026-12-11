This repository contains `cadence`, a pure-standard-library Python 3 package for
recurrence rules (`DTSTART=...;FREQ=...;...`), holiday calendars, and a scheduler that
is driven by explicit clock ticks. The visible test suite runs with
`python3 -m unittest discover` from the repository root.

You have two jobs: fix the bug reported below, and add the `ROLL` feature specified
below. Don't break any existing behaviour. All existing tests must keep passing, and
the public API (module names, class and function names, signatures) must stay the same.
Use only the standard library.

---

## Part 1: bug report

> We have a job that runs on the 31st of every month
> (`DTSTART=20240131T0900;FREQ=MONTHLY`). The documentation in `cadence/expand.py`
> says that a rule without explicit day selectors uses the day of month of `DTSTART`,
> and that a month too short for that day uses its last day instead. So we expected
> runs on Jan 31, Feb 29, Mar 31, Apr 30, May 31, ... What we actually get is
> Jan 31, Feb 29, Mar 29, Apr 29, May 29, ... once February has passed.
>
> It isn't even consistent. `Schedule.next_after(DateTime(2024, 3, 1))` returns
> Mar 31, but `next_after` on the Feb 29 occurrence returns Mar 29. `between()` windows
> that start after February give answers that disagree with plain iteration, too. The
> scheduler (including a scheduler restored with `Scheduler.load`) fires on whichever
> wrong date it lands on.
>
> Yearly rules seem to have the same problem. `DTSTART=20240229T0800;FREQ=YEARLY` gives
> Feb 28 in 2025, 2026 and 2027, which is right, but then Feb 28 again in 2028, which
> is a leap year and should be Feb 29.

Expected behaviour: every occurrence API (iteration/`take`, `first`, `next_after`,
`between`, and so the scheduler) must follow the documented rule. When a rule has no
`BYMONTHDAY` and no `BYDAY`, MONTHLY and YEARLY occurrences fall on the day of month of
`DTSTART`, clamped to the last day of each month that is too short. This applies with
any `INTERVAL` and also when `BYMONTH` selects the months. The result must not depend
on which occurrences came before.

---

## Part 2: new rule key `ROLL` (business-day adjustment)

Add an optional rule key `ROLL` that moves occurrences off non-business days instead
of dropping them.

### Definitions

* A **business day** is a date that is Monday to Friday **and**, if the rule has an
  `EXCAL` calendar, is not a holiday in that calendar (`HolidayCalendar.is_holiday`,
  with the existing observed-date semantics).
* A **nominal occurrence** is an occurrence as computed today: the expansion of each
  period, filtered by `DTSTART` and ended by `UNTIL`.

### Values

`ROLL` accepts `NONE` (the default), `FOLLOWING`, `PRECEDING` or `MODFOLLOWING`. For a
nominal occurrence whose date is not a business day:

* `FOLLOWING`: move it to the first business day after it.
* `PRECEDING`: move it to the last business day before it.
* `MODFOLLOWING`: like `FOLLOWING`, unless that lands in a different calendar month
  than the nominal date. In that case move it to the last business day before the
  nominal date, as `PRECEDING` does.

Occurrences that already fall on a business day are not moved. The time of day is
always kept. Search at most 31 days in the chosen direction. If no business day is
found within that range, raise `cadence.errors.ScheduleError`.

### Series semantics when `ROLL` is not `NONE`

1. Process nominal occurrences in chronological order and roll each one as above.
2. If a rolled occurrence is less than or equal to the previously emitted occurrence,
   drop it. This de-duplicates, so the output is strictly increasing. For example, a
   DAILY rule produces Friday, then Saturday and Sunday both roll to Monday, and the
   nominal Monday is a duplicate too.
3. `EXCAL` no longer *drops* occurrences. Holidays only count as non-business days
   that occurrences roll off. With `ROLL=NONE`, `EXCAL` keeps its current
   exclusion behaviour.
4. `COUNT` counts emitted occurrences, after rolling and de-duplication.
5. `UNTIL` and `DTSTART` apply to **nominal** occurrences, exactly as today. A rolled
   occurrence may therefore land after `UNTIL` (FOLLOWING) or before `DTSTART`
   (PRECEDING), and it is still emitted.
6. `Schedule.next_after(moment)` returns the first *emitted* (rolled) occurrence
   strictly after `moment`. `Schedule.between(start, end)` returns the emitted
   occurrences `o` with `start <= o < end`. Both must agree with plain iteration of
   the series from `DTSTART`, for rules with or without `COUNT`. For example, a
   Saturday nominal occurrence rolled to Monday is the `next_after` of a moment on
   Sunday.
7. With `ROLL=NONE`, behaviour is unchanged.

### Parsing, validation, serialization, description

* **Parser**: `ROLL=<value>` is parsed the same way as `FREQ`. The value is a word of
  ASCII letters, case-insensitive, stored uppercased in a new `Rule` field `roll`. A
  value that is not a word of letters raises `ParseError`. When the key is absent,
  `rule.roll == "NONE"`, and `Rule(...)` accepts a `roll=` keyword with default
  `"NONE"`. `roll` takes part in equality, hashing, `replace()` and `as_mapping()`
  like every other field.
* **Validation** (`check`/`validate`): every issue below uses the field `"ROLL"`.
  * A value other than the four modes is an issue.
  * A mode other than `NONE` is an issue with `FREQ=HOURLY`.
  * A mode other than `NONE` is an issue when the rule has more than one `BYHOUR`
    value or more than one `BYMINUTE` value. In other words, rolled rules must have a
    single time of day.
  * `ROLL=NONE` never causes an issue.
* **Canonical text** (`to_string`, `canonicalize`): `ROLL` comes last, after `EXCAL`,
  and is omitted when it is `NONE`. Example:
  `DTSTART=20240101T0900;FREQ=WEEKLY;BYDAY=TH;EXCAL=us;ROLL=PRECEDING`.
* **Dicts** (`to_dict` / `from_dict`): key `"roll"` holds the uppercase mode. It is
  present only when the mode is not `NONE`. `from_dict` accepts the key
  (case-insensitive value), and a missing key means `NONE`. A non-string value raises
  `ParseError`.
* **Scheduler**: `Scheduler.dump()` / `Scheduler.load()` must preserve `ROLL`, so a
  restored job's next run is computed with the same roll mode.
* **describe()**: when the mode is not `NONE`:
  * Append `", adjusted to the following business day"`,
    `", adjusted to the preceding business day"` or
    `", adjusted to the modified following business day"` at the very end of the
    description.
  * If the rule also has `EXCAL`, the phrase `", excluding holidays in '<name>'"` is
    replaced by `", with holidays from '<name>'"` in the same position.

  Example:
  `every week on Thursday at 09:00, starting 2024-11-14T09:00, 4 times, with holidays from 'us', adjusted to the preceding business day`.
  With `ROLL=NONE`, descriptions are unchanged.

Hidden tests will exercise both parts through the public API, along with the existing
test suite.
