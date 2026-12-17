from sqlmodel import Session, delete, select

from chap_core.database.model_templates_and_config_tables import ConfiguredModelDB


def test_each_test_gets_its_own_copy_of_the_seeded_template(base_engine, seeded_template_path):
    template = seeded_template_path.read_bytes()

    with Session(base_engine) as session:
        assert session.exec(select(ConfiguredModelDB)).first() is not None
        session.exec(delete(ConfiguredModelDB))
        session.commit()

    assert seeded_template_path.read_bytes() == template
