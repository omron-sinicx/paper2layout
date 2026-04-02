import React from 'react';

export default class Authors extends React.Component {
  render() {
    const authorClass = 'uk-width-1-1 uk-width-1-2@s uk-width-1-3@m';
    const affiliationClass = `uk-width-1-${this.props.affiliations.length} uk-margin-small-top`;

    return (
      <div>
        <div
          className="uk-text-primary uk-text-center uk-flex-center uk-grid-collapse"
          data-uk-grid
        >
          {this.props.authors.map((author, idx) => {
            return (
              <span className={authorClass} key={'author-' + idx}>
                <a
                  target="_blank"
                  rel="noreferrer"
                  className="uk-link-toggle"
                  href={author.url}
                >
                  {author.name}
                </a>
                <sup>{author.affiliation.join(',')}</sup>
              </span>
            );
          })}
        </div>

        <div
          className="uk-text-primary uk-text-center uk-grid-collapse uk-margin-small-top"
          data-uk-grid
        >
          {this.props.affiliations.map((affiliation, idx) => {
            return (
              <span className={affiliationClass} key={'affiliation-' + idx}>
                <sup>{idx + 1}</sup>
                {affiliation}
              </span>
            );
          })}
        </div>

        <div className="uk-text-primary uk-text-center uk-margin-small-top">
          {this.props.meta}
        </div>
      </div>
    );
  }
}
